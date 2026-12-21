#!/usr/bin/env python3
"""Separate, root-owned verifier. No candidate code runs in this interpreter."""
import argparse
from collections import Counter
import ctypes
import hashlib
import json
import os
from pathlib import Path
import re
import selectors
import shutil
import signal
import stat
import statistics
import subprocess
import sys
import tempfile
import time

BASE = Path(__file__).resolve().parent
HANDIN = Path('/app/vp')
LOGS = Path('/logs/verifier')
BUILD_SECONDS = 120
PROGRAM_SECONDS = 15
OUTPUT_BYTES = 65536
CAP = 300000
PAID = tuple(f'G{i}' for i in range(6))
COUNTS = {'long':60, **dict.fromkeys(PAID, 4)}
BUILD_UID, RUN_UID = 60301, 60302
BUILD_FILES = {'build.sh': 'ef7512920646eb0de62a51d83732a899d30e879cfa17568a4210e2626563c1f8', 'harness/main.cpp': 'd3a59184bec74b4776f68b757fb959a458b6f1e9ce52c05011e90d8c3bfbc17c'}
CKPT = re.compile(rb'CKPT c=([012]) idx=(0|[1-9][0-9]?) dt=([1-9][0-9]{0,5}) digest=([0-9a-fA-F]{8})')
DONE = re.compile(rb'DONE c0=([1-9][0-9]{0,5}) c1=([1-9][0-9]{0,5}) c2=([1-9][0-9]{0,5}) mem_crc=([0-9a-fA-F]{8})')

def sha(data):
    return hashlib.sha256(data).hexdigest()

def parse(raw, n):
    """Validate the entire byte stream, including key order, totals and EOF."""
    if not isinstance(raw,bytes) or len(raw)>OUTPUT_BYTES or not raw.endswith(b'\n'):
        raise ValueError('output framing')
    lines=raw[:-1].split(b'\n')
    steps=n//128
    if len(lines)!=3*steps+1:
        raise ValueError('line count')
    result={}
    sums=[0,0,0]
    for i,line in enumerate(lines[:-1]):
        match=CKPT.fullmatch(line)
        if not match:
            raise ValueError('checkpoint syntax')
        c,k,dt=map(int,match.groups()[:3])
        if (c,k)!=divmod(i,steps) or dt>CAP-sums[c]:
            raise ValueError('checkpoint key or duration')
        sums[c]+=dt
        result[c,k]=(dt,match[4].lower().decode('ascii'))
    match=DONE.fullmatch(lines[-1])
    if not match or list(map(int,match.groups()[:3]))!=sums:
        raise ValueError('completion or totals')
    return result,match[4].lower().decode('ascii')


class BadHandin(Exception):
    pass

def trusted_file(path):
    if path.is_symlink() or not path.is_file():
        raise RuntimeError(f'missing or unsafe verifier file {path.name}')
    return path.read_bytes()

def check(ok,reason):
    if not ok:
        raise RuntimeError(reason)

def load_cases(group):
    folder=BASE/group
    check(not folder.is_symlink() and not (folder/'references').is_symlink(),'unsafe recording path')
    manifest_bytes=trusted_file(folder/'manifest.json')
    manifest=json.loads(manifest_bytes)
    simulator=sha(trusted_file(BASE/'device_vp'))
    check(simulator==manifest['simulator_sha256'] and os.access(BASE/'device_vp',os.X_OK),'simulator mismatch')
    det_bytes=trusted_file(folder/'determinism.json')
    check(sha(det_bytes)==manifest['determinism_sha256'],'recording log changed')
    det=json.loads(det_bytes)
    check(sha(trusted_file(folder/'events.json'))==det['events_sha256'],'recorded events changed')
    check(simulator==det['simulator_sha256'] and det['equal'] and
          det['first_sha256']==det['second_sha256'],'inconsistent truth')
    entries=manifest['programs']
    check(set(entries)==set(det['runs'])=={p.name for p in folder.glob('*.asm')} and
          len(entries)==det['programs'],'program inventory changed')
    check({Path(k).stem+'.txt' for k in entries}=={p.name for p in (folder/'references').iterdir()},
          'reference inventory changed')
    expected=COUNTS if group!='evidence_parts' else dict(quiet=2,normal=2,normal_division=2,normal_memory=2)
    check(Counter(x['group'] for x in entries.values())==expected,'group denominators changed')
    cases=[]
    digests=set()
    for name,row in sorted(entries.items()):
        g=row['group']
        check(re.fullmatch(re.escape(g)+r'_[0-9a-f]{12}_[0-9]{2}\.asm',name),'invalid program name')
        prog=trusted_file(folder/name)
        ref=trusted_file(folder/'references'/(Path(name).stem+'.txt'))
        audit=det['runs'][name]
        digest=sha(prog)
        check(digest not in digests and digest==row['program_sha256']==audit['program_sha256'],
              'duplicate or changed program')
        digests.add(digest)
        check(sha(ref)==row['reference_sha256']==audit['first']['output_sha256']==
              audit['second']['output_sha256']==audit['observer']['output_sha256'],'changed reference')
        n=row['ops_per_core']
        check(128<=n<=4096 and n%128==0 and 3*n//128==row['intervals'] and
              prog.startswith(f'OPS {n}\n'.encode()),'length changed')
        cases.append((name,g,n,prog,parse(ref,n)))
    return cases,dict(simulator_sha256=simulator,manifest_sha256=sha(manifest_bytes),
                      recording_sha256=det['first_sha256'])

def configure():
    # Keep orphaned double-fork descendants under this supervisor, even after
    # setsid(). Disallow acquiring privileges through exec in any child.
    prctl=ctypes.CDLL(None,use_errno=True).prctl
    for cmd in (36,38):  # PR_SET_CHILD_SUBREAPER, PR_SET_NO_NEW_PRIVS
        if prctl(cmd,1,0,0,0)!=0:
            raise OSError(ctypes.get_errno(),'isolation unavailable')
    check(Path('/proc/thread-self/children').is_file(),'process accounting unavailable')
    for exe in ('g++','nm','python3','bash','dirname'):
        check(shutil.which(exe,path='/usr/bin:/bin') is not None,'missing tool '+exe)
    check(Path('/opt/systemc/include/systemc').is_file() and
          Path('/opt/systemc/lib/libsystemc.so').is_file(),'missing SystemC')
    check(os.access(BASE/'build.sh',os.X_OK),'build script not executable')
    for file,digest in BUILD_FILES.items():
        check(sha(trusted_file(BASE/file))==digest,'verifier build input changed')

def reap():
    # Run after reaping the direct child. A child tree cannot escape by
    # changing user-visible process names or creating another process group.
    while True:
        children=Path('/proc/thread-self/children').read_text().split()
        if not children:
            return
        for pid in map(int,children):
            try:
                os.kill(pid,signal.SIGKILL)
            except ProcessLookupError:
                pass
        while True:
            try:
                pid,_=os.waitpid(-1,os.WNOHANG)
            except ChildProcessError:
                return
            if pid==0:
                break

def invoke(argv,uid,cwd,seconds,data=None):
    building=data is None
    env={'PATH':'/usr/bin:/bin','LANG':'C','LC_ALL':'C','HOME':str(cwd),
         'SYSTEMC_HOME':'/opt/systemc','SC_COPYRIGHT_MESSAGE':'DISABLE',
         'PYTHONSAFEPATH':'1','PYTHONNOUSERSITE':'1','PYTHONDONTWRITEBYTECODE':'1'}
    if building:
        env['TMPDIR']=str(cwd)
    deadline=time.monotonic()+seconds
    p=subprocess.Popen(argv,cwd=cwd,env=env,close_fds=True,start_new_session=True,
                       user=uid,group=uid,extra_groups=(),umask=0o077,
                       stdin=subprocess.DEVNULL if building else subprocess.PIPE,
                       stdout=subprocess.PIPE,stderr=subprocess.STDOUT if building else subprocess.DEVNULL)
    buf=bytearray()
    reason=None
    try:
        # Drain output concurrently with writing the program. A child that
        # forks, closes pipes early, floods stdout or never reads cannot hang us.
        with selectors.DefaultSelector() as mux:
            os.set_blocking(p.stdout.fileno(),False)
            mux.register(p.stdout,selectors.EVENT_READ)
            if not building:
                todo=memoryview(data)
                os.set_blocking(p.stdin.fileno(),False)
                mux.register(p.stdin,selectors.EVENT_WRITE)
            while mux.get_map():
                remaining=deadline-time.monotonic()
                if remaining<=0:
                    reason='timeout'
                    break
                for key,_ in mux.select(min(remaining,0.1)):
                    f=key.fileobj
                    if f is p.stdin:
                        try:
                            todo=todo[os.write(f.fileno(),todo):]
                        except BrokenPipeError:
                            todo=todo[:0]
                        if not todo:
                            mux.unregister(f)
                            f.close()
                    else:
                        chunk=os.read(f.fileno(),16384)
                        if not chunk:
                            mux.unregister(f)
                            f.close()
                        else:
                            buf.extend(chunk)
                            if building:
                                # Keep a rolling compiler diagnostic, without limiting build output.
                                del buf[:-32768]
                            elif len(buf)>OUTPUT_BYTES:
                                reason='output limit'
                                break
                if reason:
                    break
                if p.poll() is not None:
                    reap()
            if not reason:
                try:
                    code=p.wait(timeout=max(0,deadline-time.monotonic()))
                    if code:
                        reason=f'exit {code}'
                except subprocess.TimeoutExpired:
                    reason='timeout'
    finally:
        if p.poll() is None:
            p.kill()
        p.wait()
        reap()
        for f in (p.stdin,p.stdout):
            if f:
                f.close()
    return bytes(buf),reason

def read_handin(path):
    st=path.lstat()
    if not stat.S_ISREG(st.st_mode):
        raise BadHandin('a regular source file is required')
    with os.fdopen(os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK),'rb') as f:
        return f.read()

def stage(work):
    if HANDIN.parent.is_symlink() or HANDIN.is_symlink() or not HANDIN.is_dir():
        raise BadHandin('missing or symlinked /app/vp')
    for name in ('device_vp.cpp','device_vp.h'):
        if not (HANDIN/name).is_file():
            raise BadHandin('missing '+name)
    # Copy ordinary includes too, including extensionless headers. Neither old
    # binaries nor files in the harness/build trees enter candidate compilation.
    pending=[HANDIN]
    while pending:
        directory=pending.pop()
        for src in directory.iterdir():
            rel=src.relative_to(HANDIN)
            if rel.parts[0] in ('harness','build','build.sh'):
                continue
            if src.is_symlink():
                raise BadHandin(f'unsupported link: {rel}')
            if rel.parts==('device_vp',):
                continue
            dst=work/rel
            if src.is_dir():
                dst.mkdir(mode=0o755)
                dst.chmod(0o755)
                pending.append(src)
            else:
                dst.write_bytes(read_handin(src))
                dst.chmod(0o644)
    (work/'harness').mkdir()
    (work/'harness').chmod(0o755)
    for name,mode in [('harness/main.cpp',0o644),('build.sh',0o755)]:
        (work/name).write_bytes(trusted_file(BASE/name))
        (work/name).chmod(mode)
    # The build user may create a binary, but cannot unlink trusted inputs.
    os.chown(work,0,BUILD_UID)
    work.chmod(0o1770)

def compile_handin(root):
    work=root/'build'
    work.mkdir()
    stage(work)
    logs,reason=invoke([str(work/'build.sh')],BUILD_UID,work,BUILD_SECONDS)
    if reason:
        raise BadHandin('build '+reason+' '+logs.decode('utf-8','replace').strip())
    artifact=work/'device_vp'
    if artifact.is_symlink() or not artifact.is_file():
        raise BadHandin('missing or symlinked build output')
    st=artifact.lstat()
    if st.st_uid!=BUILD_UID or st.st_nlink!=1 or not st.st_mode & stat.S_IXUSR:
        raise BadHandin('invalid build output')
    run=root/'run'
    run.mkdir()
    run.chmod(0o711)
    executable=run/'device_vp'
    executable.write_bytes(read_handin(artifact))
    executable.chmod(0o111)
    return executable

def compare(case,observed,failure):
    name,g,n,_,(wanted,memory)=case
    result=dict(program=name,group=g,intervals=3*n//128,exact=0,within_one=0,
                errors=[],first_wrong=None,failure=failure,memory_exact=False,passed=False)
    if failure:
        result['first_wrong']=dict(core=0,index=0,reason=failure)
        return result
    actual,crc=observed
    result['memory_exact']=crc==memory
    for key,(dt,reg) in wanted.items():
        value,digest=actual[key]
        error=abs(value-dt)
        result['errors'].append(error)
        result['exact']+=int(error==0 and reg==digest)
        result['within_one']+=int(error<=1 and reg==digest)
        if (error or reg!=digest) and result['first_wrong'] is None:
            result['first_wrong']=dict(core=key[0],index=key[1],wanted=dt,actual=value,digest_exact=reg==digest)
    result['passed']=result['memory_exact'] and result['exact']==result['intervals']
    return result

def summarize(rows):
    total=sum(x['intervals'] for x in rows)
    exact=sum(x['exact'] for x in rows)
    near=sum(x['within_one'] for x in rows)
    passed=sum(x['passed'] for x in rows)
    errors=[e for x in rows for e in x['errors']]
    first=next((dict(program=x['program'],**x['first_wrong']) for x in rows if x['first_wrong']),None)
    return dict(programs=len(rows),passed=passed,pass_share=passed/len(rows),
                intervals=total,exact=exact,checkpoint_share=exact/total,within_one=near,
                within_one_share=near/total,median_error=statistics.median(errors) if errors else None,
                first_wrong=first,failures=dict(Counter(x['failure'] for x in rows if x['failure'])))

def grade(cases,root,diagnostic):
    rows=[]
    executable=None
    error=None
    try:
        executable=compile_handin(root)
    except BadHandin as exc:
        error=str(exc)
    runs=0
    for case in cases:
        _,_,n,program,_=case
        actual=None
        reason='build failed'
        if executable:
            raw,reason=invoke([str(executable),'--prog','-'],RUN_UID,executable.parent,PROGRAM_SECONDS,program)
            runs+=1
            if not reason:
                try:
                    actual=parse(raw,n)
                except ValueError as exc:
                    reason=str(exc)
        row=compare(case,actual,reason)
        row["stdout_sha256"]=sha(raw) if executable else None
        rows.append(row)
    groups={g:summarize([r for r in rows if r['group']==g]) for g in sorted({r['group'] for r in rows})}
    overall=summarize(rows)
    for row in rows:
        errors=row.pop('errors')
        row['median_error']=statistics.median(errors) if errors else None
    summary=dict(handin_built=bool(executable),build_error=error,handin_ran=runs>0,programs_run=runs,
                 handin=str(HANDIN),groups=groups,overall=overall,checkpoint_share=overall['checkpoint_share'],
                 isolation=dict(status='active',build_uid=BUILD_UID,run_uid=RUN_UID,stdin=True,subreaper=True,
                                no_new_privileges=True,children_reaped=True),results=rows)
    if not diagnostic:
        long_strict_pass=groups['long']['pass_share']
        paid_groups=[groups[g]['pass_share'] for g in PAID]
        reward=0.8 * long_strict_pass + 0.2 * statistics.mean(paid_groups)
        summary.update(reward=reward,long_pass=groups['long']['passed'],long_total=groups['long']['programs'])
    return summary

def publish(file,obj):
    data=(json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
    fd,temp=tempfile.mkstemp(dir=LOGS,prefix='.pending-')
    with os.fdopen(fd,'wb') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    # Directory is private and the target must not exist, including a dangling link.
    # In a separate Harbor run the trusted host reads the results through
    # a bind mount. Keep mode 0600 for its owner, after all children are gone.
    owner=LOGS.stat().st_uid
    if owner!=0:
        os.chown(temp,owner,-1)
    os.link(temp,LOGS/file)
    os.unlink(temp)

def protect(directory):
    st=directory.lstat()
    check(stat.S_ISDIR(st.st_mode),'unsafe verifier directory')
    if directory==LOGS:
        check(st.st_uid not in (BUILD_UID,RUN_UID),'untrusted log directory owner')
    else:
        check(st.st_uid==0,'verifier directory must belong to root')
    if stat.S_IMODE(st.st_mode)!=0o700:
        directory.chmod(0o700)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--set',choices=['hidden_seed_a','hidden_seed_b','evidence_parts'],default='hidden_seed_a')
    args=parser.parse_args()
    check(os.geteuid()==0,'root required')
    os.umask(0o077)
    check(not LOGS.parent.is_symlink(),'unsafe logs path')
    LOGS.mkdir(mode=0o700,parents=True,exist_ok=True)
    protect(LOGS)
    for filename in ('reward.json','reward.txt','summary.json'):
        path=LOGS/filename
        check(not path.is_symlink(),'refused output symlink')
        if path.exists():
            st=path.lstat()
            check(stat.S_ISREG(st.st_mode) and st.st_nlink==1,'unsafe prior output')
            path.unlink()
    protect(BASE)
    configure()
    cases,truth=load_cases(args.set)
    diagnostic=args.set=='evidence_parts'
    with tempfile.TemporaryDirectory(prefix='verify-',dir='/tmp') as tmp:
        root=Path(tmp)
        root.chmod(0o711)
        summary=grade(cases,root,diagnostic)
    reap()
    summary.update(recordings=truth,program_set=args.set)
    publish('summary.json',summary)
    if not diagnostic:
        publish('reward.json',{'reward':summary['reward']})

if __name__=='__main__':
    main()
