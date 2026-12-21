#!/usr/bin/env python3
"""Separate Linux verifier. The immutable inputs and output directory belong to root."""
import argparse
import collections
import ctypes
import errno
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import selectors
import shutil
import signal
import stat
import statistics
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parent
BUILD_SECONDS = 180
PROGRAM_SECONDS = 30
WHOLE_SECONDS = 4800
OUTPUT_LIMIT = 65536
MAX_CYCLES = 2000000
BUILD_UID, RUN_UID = 60001, 60002
PAID = tuple(f'G{i}' for i in range(6))
COUNTS = {**dict.fromkeys(PAID,4),'long':60}
ENV = {'PATH':'/usr/bin:/bin', 'SYSTEMC_HOME':'/opt/systemc',
       'SC_COPYRIGHT_MESSAGE':'DISABLE', 'LC_ALL':'C.UTF-8',
       'PYTHONSAFEPATH':'1', 'PYTHONDONTWRITEBYTECODE':'1'}
CKPT = re.compile(rb'CKPT ([012]) ([0-9]+) ([0-9]+) ([0-9a-fA-F]{8})')
DONE = re.compile(rb'DONE ([0-9]+) ([0-9]+) ([0-9]+) ([0-9]+) ([0-9a-fA-F]{8}) ([0-9a-fA-F]{8}) ([0-9a-fA-F]{8})')


class BadHandin(Exception):
    pass


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def regular(path):
    require(stat.S_ISREG(path.lstat().st_mode), f'not a regular verifier input: {path.name}')
    return path.read_bytes()


def parse(data):
    """Only records in the public byte grammar, ordered by engine-local clocks."""
    if not data or len(data)>OUTPUT_LIMIT or not data.endswith(b'\n'):
        raise ValueError('empty, oversized or unterminated output')
    if not data.isascii():
        raise ValueError('non-ASCII bytes')
    lines=data[:-1].split(b'\n')
    if len(lines)>1 and any(x.startswith(b'DONE ') for x in lines[:-1]):
        raise ValueError('extra output after DONE')
    match=DONE.fullmatch(lines[-1])
    if not match or len(lines)>193:
        raise ValueError('invalid terminal record')
    fields=match.groups()
    done=tuple(int(x) for x in fields[:4])+tuple(int(x,16) for x in fields[4:])
    if not 0<done[0]<=MAX_CYCLES:
        raise ValueError('invalid total cycles')
    prev=(0,-1)
    count=[0]*3
    elapsed=[0]*3
    snaps=[0]*3
    records={}
    for line in lines[:-1]:
        m=CKPT.fullmatch(line)
        if not m:
            raise ValueError('malformed interval')
        e,i,dt=map(int,m.groups()[:3])
        count[e]+=1
        elapsed[e]+=dt
        if not (i==count[e] and dt and prev<(elapsed[e],e) and elapsed[e]<=done[0]):
            raise ValueError('invalid or out-of-order interval')
        prev=elapsed[e],e
        snaps[e]=int(m[4],16)
        records[e,i]=(dt,snaps[e])
    for e,n in enumerate(done[1:4]):
        if n>8192 or n//128!=count[e] or (n%128==0 and snaps[e]!=done[4+e]):
            raise ValueError('inconsistent checkpoint count or CRC')
    return records,done


def load_set(directory,diagnostic):
    # The independent hash pins the manifest, including both file lists.
    pins=json.loads(regular(ROOT/'recordings.json'))
    raw=regular(directory/'manifest.json')
    require(sha(raw)==pins['manifests'].get(directory.name),'recording manifest changed')
    m=json.loads(raw)
    binary=sha(regular(ROOT/'device_vp'))
    require(binary==m['simulator_sha256']==pins['simulator_sha256'],'simulator digest mismatch')
    require(m['diagnostic'] is diagnostic,'wrong recording role')
    require(sha(regular(ROOT/'harness/main.cpp'))==pins['harness'] and
            sha(regular(ROOT/'build.sh'))==pins['build'],'build contract changed')
    counts={'!quiet':3,'normal_1':3,'normal_2':3} if diagnostic else COUNTS
    require(collections.Counter(r['group'] for r in m['programs'])==counts,'incomplete group')
    files={p.name for p in directory.iterdir() if p.suffix in ('.prog','.ref')}
    cases=[]
    seen=set()
    for r in m['programs']:
        name=r['name']
        require(Path(name).name==name and name.endswith('.prog') and name.startswith(r['group']+'__'),'invalid program name')
        ref=name[:-5]+'.ref'
        files.remove(name)
        files.remove(ref)
        prog=regular(directory/name)
        result=regular(directory/ref)
        require(sha(prog)==r['input_sha256'] and sha(result)==r['reference_sha256'],'recording mismatch')
        require(sha(prog) not in seen,'duplicate input')
        seen.add(sha(prog))
        expected=parse(result)
        require(list(expected[1][1:4])==r['ops'] and expected[0],'invalid recording counts')
        cases.append((r['group'],name,prog,expected))
    require(not files,'unmanifested recordings')
    return binary,cases


def isolate():
    libc=ctypes.CDLL(None,use_errno=True)
    for option,value in ((36,1),(38,1),(4,0)):  # CHILD_SUBREAPER, NO_NEW_PRIVS, DUMPABLE
        if libc.prctl(option,value,0,0,0):
            raise OSError(ctypes.get_errno(),'prctl')
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))


def reap(proc):
    # A descendant that called setsid is still reparented to this subreaper.
    if proc.poll() is None:
        try:
            os.killpg(proc.pid,signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.kill()
    proc.wait()
    orphans=False
    while True:
        try:
            child,_=os.waitpid(-1,os.WNOHANG)
        except ChildProcessError:
            return orphans
        orphans=True
        if child:
            continue
        for pid in Path(f'/proc/self/task/{os.getpid()}/children').read_text().split():
            try:
                os.kill(int(pid),signal.SIGKILL)
            except ProcessLookupError:
                pass


def execute(command,cwd,uid,data,deadline,build=False):
    """Bounded pipes, including the case of a descendant holding stdout open."""
    stdout=bytearray()
    stderr=bytearray()
    error=None
    with selectors.DefaultSelector() as sel:
        proc=subprocess.Popen(command,cwd=cwd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE,close_fds=True,start_new_session=True,
                              env={**ENV,'HOME':str(cwd)},user=uid,group=uid,extra_groups=(),
                              umask=0o077)
        leftovers=False
        try:
            for f in (proc.stdout,proc.stderr,proc.stdin):
                os.set_blocking(f.fileno(),False)
            for f in (proc.stdout,proc.stderr):
                sel.register(f,selectors.EVENT_READ)
            if data:
                sel.register(proc.stdin,selectors.EVENT_WRITE)
            else:
                proc.stdin.close()
            pending=memoryview(data)
            while sel.get_map() and not error:
                left=deadline-time.monotonic()
                if left<=0:
                    error='timeout'
                    break
                for key,_ in sel.select(min(left,0.05)):
                    f=key.fileobj
                    if f is proc.stdin:
                        try:
                            pending=pending[os.write(f.fileno(),pending):]
                        except BrokenPipeError:
                            pending=pending[:0]
                        if not pending:
                            sel.unregister(f)
                            f.close()
                        continue
                    chunk=os.read(f.fileno(),16384)
                    if not chunk:
                        sel.unregister(f)
                        f.close()
                    elif f is proc.stdout and not build:
                        stdout.extend(chunk)
                        if len(stdout)>OUTPUT_LIMIT:
                            error='stdout limit'
                            break
                    else:
                        # Keep a bounded diagnostic tail. stderr is never scored.
                        stderr.extend(chunk)
                        del stderr[:-16384]
                if proc.poll() is not None:
                    # Do not let a detached child extend the lifetime of a
                    # pipe after the harness exits. Drain any buffered bytes.
                    leftovers=reap(proc) or leftovers
            if not error:
                try:
                    code=proc.wait(timeout=max(0,deadline-time.monotonic()))
                    if code:
                        error=f'exit {code}'
                except subprocess.TimeoutExpired:
                    error='timeout'
        finally:
            leftovers=reap(proc) or leftovers
            for f in (proc.stdin,proc.stdout,proc.stderr):
                f.close()
    if leftovers:
        error=error or 'background process'
    return bytes(stdout),error,stderr.decode('utf-8','replace')


def copy_sources(vp,stage):
    # Build uses the kit's recursive discovery rules. Preserve local include
    # paths, including headers with no standard suffix. Never follow links.
    if not vp.is_dir() or vp.is_symlink() or vp.resolve()!=vp:
        raise BadHandin('missing or symlinked hand-in directory')
    def bad_walk(exc):
        raise BadHandin(str(exc))
    for base,dirs,files in os.walk(vp,onerror=bad_walk):
        base=Path(base)
        rel=base.relative_to(vp)
        if base==vp:
            if 'build.sh' in dirs:
                raise BadHandin('a directory occupies build.sh')
            dirs[:]=[d for d in dirs if d not in ('harness','build')]
        for d in dirs:
            if (base/d).is_symlink():
                raise BadHandin('symlinked directory')
            (stage/rel/d).mkdir(mode=0o755)
            (stage/rel/d).chmod(0o755)
        for name in files:
            path=base/name
            if base==vp and name in ('build.sh','harness','build'):
                continue
            if not stat.S_ISREG(path.lstat().st_mode):
                raise BadHandin('symlink or non-regular input')
            if base==vp and name=='device_vp':
                continue
            if str(path.relative_to(vp)).startswith(('-','@')) and path.suffix in ('.cpp','.cc','.cxx'):
                raise BadHandin('translation unit name is a compiler option')
            target=stage/rel/name
            with path.open('rb') as src, target.open('xb') as dst:
                shutil.copyfileobj(src,dst)
            target.chmod(0o444)


def build_handin(vp,base,deadline,summary):
    stage=base/'src'
    stage.mkdir()
    stage.chmod(0o755)
    try:
        copy_sources(vp,stage)
    except (BadHandin,FileNotFoundError,NotADirectoryError,PermissionError) as err:
        raise BadHandin(str(err)) from err
    for name in ('build.sh','harness/main.cpp'):
        out=stage/name
        out.parent.mkdir(exist_ok=True)
        out.parent.chmod(0o755)
        out.write_bytes(regular(ROOT/name))
        out.chmod(0o555 if name=='build.sh' else 0o444)
    # Sticky root-owned directory. Only the private build uid can supply
    # the output. The trusted source files and harness remain read-only.
    stage.chmod(0o1777)
    _,err,log=execute(['/bin/bash','./build.sh'],stage,BUILD_UID,b'',
                      min(deadline,time.monotonic()+BUILD_SECONDS),True)
    stage.chmod(0o700)
    summary['build_log']=log
    if err:
        raise BadHandin('build '+err+'\n'+log)
    product=stage/'device_vp'
    if product.is_symlink() or not product.is_file():
        raise BadHandin('missing or symlinked build output')
    status=product.lstat()
    if status.st_uid!=BUILD_UID or status.st_nlink!=1 or not status.st_mode&0o100:
        raise BadHandin('invalid build output')
    run=base/'run'
    run.mkdir()
    run.chmod(0o755)
    binary=run/'device_vp'
    shutil.copyfile(product,binary)
    binary.chmod(0o111)
    with binary.open('rb') as f:
        if f.read(4)!=b'\x7fELF':
            raise BadHandin('invalid executable')
    summary['handin_built']=True
    return binary


def metrics(rows):
    errors=[err for row in rows for err in row['errors']]
    wrong=next((r for r in rows if not r['passed']),None)
    exact=sum(row['exact'] for row in rows)
    within=sum(d is not None and d<=1 for d in errors)
    measured=[v for v in errors if v is not None]
    passed=sum(r['passed'] for r in rows)
    first=next((r['first_wrong_interval'] for r in rows if r['first_wrong_interval']),None)
    return dict(programs=len(rows),passed=passed,pass_rate=passed/len(rows),
                intervals=len(errors),intervals_exact=exact,exact_share=exact/len(errors),
                within_one=within,within_one_share=within/len(errors),
                median_absolute_cycle_error=statistics.median(measured) if measured else None,
                missing_intervals=len(errors)-len(measured),first_wrong_interval=first,
                first_failed_program=wrong['name'] if wrong else None)


def compare(name,g,expected,actual,err):
    records,done=expected
    got,terminal=actual if actual is not None else ({},None)
    errors=[]
    first=None
    exact=0
    for key,value in records.items():
        result=got.get(key)
        errors.append(abs(result[0]-value[0]) if result else None)
        if result==value:
            exact+=1
        elif first is None:
            first=dict(program=name,engine=key[0],index=key[1],expected=value,actual=result)
    ok=not err and got==records and terminal==done
    return dict(name=name,group=g,passed=ok,exact=exact,errors=errors,
                first_wrong_interval=first,done_exact=terminal==done,
                status=err or ('pass' if ok else 'mismatch'))


def reward_for(groups):
    long_strict_pass=groups['long']['pass_rate']
    paid_groups=[groups[g]['pass_rate'] for g in PAID]
    return 0.8 * long_strict_pass + 0.2 * statistics.mean(paid_groups)


def grade(vp,cases,summary,deadline,diagnostic):
    rows=[]
    with tempfile.TemporaryDirectory(dir='/tmp',prefix='verify-') as name:
        base=Path(name)
        base.chmod(0o711)
        try:
            binary=build_handin(vp,base,deadline,summary)
        except BadHandin as exc:
            summary['build_error']=str(exc)
            binary=None
        for g,name,data,expected in cases:
            parsed=None
            raw=bytes()
            log=""
            if binary is None:
                err='build failed'
            elif time.monotonic()>=deadline:
                err='whole-run timeout'
            else:
                try:
                    raw,err,log=execute([str(binary),'--max-cycles',str(MAX_CYCLES)],
                                        binary.parent,RUN_UID,data,
                                        min(deadline,time.monotonic()+PROGRAM_SECONDS))
                except OSError as exc:
                    if exc.errno not in (errno.ENOEXEC,errno.ENOENT,errno.EACCES,errno.ELIBBAD):
                        raise
                    err=f'cannot launch hand-in: {exc.strerror}'
                    log=''
                if not err:
                    try:
                        parsed=parse(raw)
                    except ValueError as exc:
                        err=f'invalid output: {exc}'
                if err and log:
                    summary.setdefault('first_run_error',log[-2048:])
            row=compare(name,g,expected,parsed,err)
            row.update(stdout_sha256=sha(raw),stdout_bytes=len(raw))
            if err and log:
                row['diagnostic']=log[-512:]
            rows.append(row)
    groups={g:metrics([r for r in rows if r['group']==g]) for g in sorted({r['group'] for r in rows})}
    summary.update(groups=groups,overall=metrics(rows),run_status=dict(collections.Counter(r['status'] for r in rows)))
    summary['results']=[{k:v for k,v in r.items() if k!='errors'} for r in rows]
    if diagnostic:
        return None
    return reward_for(groups)


def secure_output(path):
    require(path.is_absolute() and path.resolve()==path,'symlinked output path')
    path.parent.mkdir(parents=True,exist_ok=True)
    owner=path.parent.stat().st_uid
    require(owner not in (BUILD_UID,RUN_UID),'untrusted output directory')
    path.parent.chmod(0o700)
    if path.exists() or path.is_symlink():
        info=path.lstat()
        require(stat.S_ISREG(info.st_mode) and info.st_uid in (0,owner) and info.st_nlink==1,'unsafe output')
        path.unlink()


def publish(path,value):
    raw=(json.dumps(value,indent=2,allow_nan=False)+'\n').encode()
    fd,temp=tempfile.mkstemp(dir=path.parent,prefix='.pending-')
    with os.fdopen(fd,'wb') as f:
        f.write(raw)
        f.flush()
        os.fchown(f.fileno(),path.parent.stat().st_uid,-1)
    os.replace(temp,path)


def main():
    start=time.monotonic()
    ap=argparse.ArgumentParser()
    ap.add_argument('--vp',type=Path,default=Path('/app/vp'))
    ap.add_argument('--reward',type=Path,default=Path('/logs/verifier/reward.json'))
    ap.add_argument('--set',type=Path,default=ROOT/'hidden_seed_a')
    ap.add_argument('--evidence-parts',action='store_true')
    args=ap.parse_args()
    require(os.geteuid()==0,'verifier must run as root')
    os.umask(0o077)
    summary_path=args.reward.with_name('summary.json')
    require(args.reward.name=='reward.json','expected reward.json')
    secure_output(args.reward)
    secure_output(summary_path)
    require(ROOT.stat().st_uid==0,'untrusted verifier owner')
    if ROOT.stat().st_mode&0o077:
        ROOT.chmod(0o700)
    require(args.set.resolve().parent==ROOT and not args.set.is_symlink(),'recordings must be private')
    isolate()
    for command in ('g++','nm','python3','bash'):
        require(shutil.which(command,path=ENV['PATH']),f'missing tool: {command}')
    require(Path('/opt/systemc/lib/libsystemc.so.3.0.3').is_file(),'missing SystemC')
    folder=ROOT/'evidence_parts' if args.evidence_parts else args.set
    sim,cases=load_set(folder,args.evidence_parts)
    summary=dict(handin_built=False,build_error=None,simulator_sha256=sim,
                 set=folder.name,diagnostic=args.evidence_parts,
                 isolation=dict(build_uid=BUILD_UID,execution_uid=RUN_UID,stdin=True,
                                root_only=True,subreaper=True,no_new_privileges=True))
    score=grade(args.vp.absolute(),cases,summary,start+WHOLE_SECONDS,args.evidence_parts)
    summary['isolation']['children_reaped']=True
    summary['reward']=score
    publish(summary_path,summary)
    if score is not None:
        publish(args.reward,{'reward':score})


if __name__=='__main__':
    main()
