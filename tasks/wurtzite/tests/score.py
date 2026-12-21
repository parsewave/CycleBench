#!/usr/bin/env python3
"""Root verifier for a separate, offline Linux container. No generator or solution imports."""
import argparse
from collections import Counter
import ctypes
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import selectors
import shutil
import signal
import stat
from statistics import mean, median
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parent
PROGRAM_SECONDS = 30
BUILD_SECONDS = 240
OUTPUT_BYTES = 65536
LENGTHS = {"G0":[512]*3+[768], **{f"G{i}":[768,1024,1024,1280] for i in range(1,6)},
           "long":[1536]*10+[1792]*10+[2048]*20+[2304]*10+[2560]*10}
BUILD_UID, RUN_UID = 65533, 65534
LIBC = ctypes.CDLL(None, use_errno=True)
LINE = re.compile(rb'CKPT c=([01]) idx=(0|[1-9][0-9]?) delta=([1-9][0-9]{0,5}) crc=([0-9a-f]{8})')
ENV = {"PATH":"/usr/bin:/bin", "LC_ALL":"C", "SYSTEMC_HOME":"/opt/systemc",
       "SC_COPYRIGHT_MESSAGE":"DISABLE","PYTHONNOUSERSITE":"1","PYTHONSAFEPATH":"1",
       "PYTHONDONTWRITEBYTECODE":"1"}

def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)

def sha(data):
    return hashlib.sha256(data).hexdigest()

def verified(path, digest):
    require(not path.is_symlink() and path.is_file(), f"missing or unsafe {path.name}")
    raw=path.read_bytes()
    require(sha(raw)==digest, f"changed {path.name}")
    return raw

def parse(raw):
    """The harness emits canonical ASCII with exactly one LF after the status."""
    if len(raw)>OUTPUT_BYTES or not raw.endswith(b'\n'):
        raise ValueError('invalid length or terminator')
    lines=raw[:-1].split(b'\n')
    status=lines.pop()
    if status not in (b'STATUS OK',b'STATUS TIMEOUT'):
        raise ValueError('invalid terminal record')
    elapsed=[0,0]
    index=[0,0]
    previous=(0,-1)
    records=[]
    for line in lines:
        match=LINE.fullmatch(line)
        if not match:
            raise ValueError('invalid checkpoint')
        c,i,d=map(int,match.groups()[:3])
        elapsed[c]+=d
        if i!=index[c] or i>=32 or elapsed[c]>200000 or (elapsed[c],c)<=previous:
            raise ValueError('invalid checkpoint index, duration or order')
        previous=(elapsed[c],c)
        index[c]+=1
        records.append((c,i,d,match[4].decode('ascii')))
    return records,status.decode('ascii')

def load_set(folder,simulator):
    seal=json.loads((ROOT/'determinism.json').read_bytes())
    for name in ('harness/main.cpp','build.sh'):
        verified(ROOT/name,seal['inputs'][name])
    binary=verified(simulator,seal['simulator_sha256'])
    require(binary.startswith(b'\x7fELF') and sha(binary)==seal['inputs']['device_vp'],'invalid simulator')
    require(folder.is_dir() and not folder.is_symlink(),'missing set')
    path=folder/'determinism.json'
    dig=sha(path.read_bytes())
    names=[k for k,v in seal['sets'].items() if v['determinism_sha256']==dig]
    require(len(names)==1,'unrecognized recording')
    name=names[0]
    desc=seal['sets'][name]
    meta=json.loads(verified(path,dig))
    ref=json.loads(verified(folder/'references.json',desc['references_sha256']))
    require(meta['references_sha256']==desc['references_sha256'] and
            meta['simulator_sha256']==ref['simulator_sha256']==desc['simulator_sha256']==sha(binary),
            'simulator identity mismatch')
    outs=ref['outputs']
    actual={p.name for p in folder.glob('*.wprog')}
    require(set(outs)==set(meta['program_sha256'])==actual and
            len(outs)==desc['programs']==meta['programs'] and meta['processes']==2*len(outs),
            'program list mismatch')
    hashes={k:sha(v.encode('ascii')) for k,v in outs.items()}
    require(meta['stdout_sha256']==[hashes,hashes] and meta['equal'] is True and
            sha(json.dumps(hashes,sort_keys=True).encode())==meta['run1_sha256']==meta['run2_sha256'],
            'recording hashes disagree')
    cases=[]
    sizes={}
    for filename in sorted(actual):
        group=filename.split('_')[0]
        data=verified(folder/filename,meta['program_sha256'][filename])
        require(0<len(data)<=1048576,'invalid program size')
        records,status=parse(outs[filename].encode('ascii'))
        require(records and status=='STATUS OK','incomplete reference')
        if name=='evidence_parts':
            require(len(records)=={'quiet':1,'one':1,'two':2}[group],'wrong evidence length')
        else:
            counts=Counter(c for c,_,_,_ in records)
            require(counts[0]==counts[1],'unbalanced checkpoints')
            sizes.setdefault(group,[]).append(counts[0]*256)
        cases.append((group,filename,data,records,status))
    require(len(set(x[2] for x in cases))==len(cases),'duplicate program')
    if name!='evidence_parts':
        require({g:sorted(v) for g,v in sizes.items()}==LENGTHS,'wrong graded shape')
    return name,cases,sha(binary)

def prctl(option):
    if LIBC.prctl(option,1,0,0,0)!=0:
        raise OSError(ctypes.get_errno(),'prctl failed')

descendants_reaped=0

def reap():
    global descendants_reaped
    # PR_SET_CHILD_SUBREAPER makes detached descendants children of this
    # verifier when their parents die, even across a double fork and setsid.
    pid=os.getpid()
    children=Path(f'/proc/{pid}/task/{pid}/children')
    killed=0
    while True:
        try:
            child,_=os.waitpid(-1,os.WNOHANG)
        except ChildProcessError:
            descendants_reaped+=killed
            return killed
        if child:
            killed+=1
            continue
        for child in children.read_text().split():
            try:
                os.kill(int(child),signal.SIGKILL)
            except ProcessLookupError:
                pass
        time.sleep(0.002)

def launch(command, directory, seconds, payload=None):
    running=payload is not None
    uid=RUN_UID if running else BUILD_UID
    def drop():
        prctl(38)  # NO_NEW_PRIVS, also during compilation
        if running:
            os.chroot(directory)
            os.chdir('/')
        os.setgroups([])
        os.setgid(uid)
        os.setuid(uid)
        os.umask(0o077)

    env=dict(ENV)
    if not running:
        env.update(HOME=str(directory),TMPDIR=str(directory))
    start=time.monotonic()
    issue=None
    captured=bytearray()
    # Anonymous input, with no host path or case identifier. Build diagnostics
    # are drained even when only their tail is retained for the summary.
    with os.fdopen(os.memfd_create('stdin',os.MFD_ALLOW_SEALING),'w+b',buffering=0) as inp:
        if running:
            require(inp.write(payload)==len(payload),'short program write')
            inp.seek(0)
        fcntl.fcntl(inp,fcntl.F_ADD_SEALS,fcntl.F_SEAL_WRITE | fcntl.F_SEAL_GROW |
                    fcntl.F_SEAL_SHRINK | fcntl.F_SEAL_SEAL)
        proc=subprocess.Popen(command,stdin=inp,stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL if running else subprocess.STDOUT,
            cwd=directory,env=env,close_fds=True,start_new_session=True,preexec_fn=drop)
        try:
            with selectors.DefaultSelector() as selector:
                selector.register(proc.stdout,selectors.EVENT_READ)
                while True:
                    remaining=start+seconds-time.monotonic()
                    if remaining<=0:
                        issue='timeout'
                        break
                    if not selector.select(min(remaining,0.05)):
                        if proc.poll() is not None:
                            # A descendant kept the pipe open after exit.
                            reap()
                        continue
                    part=os.read(proc.stdout.fileno(),OUTPUT_BYTES+1)
                    if not part:
                        try:
                            proc.wait(timeout=max(0,start+seconds-time.monotonic()))
                        except subprocess.TimeoutExpired:
                            issue='timeout'
                        break
                    captured.extend(part)
                    if running and len(captured)>OUTPUT_BYTES:
                        issue='output limit'
                        break
                    if not running:
                        del captured[:-OUTPUT_BYTES]
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
            proc.stdout.close()
            reap()
        if running and not issue and not proc.returncode and inp.tell()!=len(payload):
            issue='input not consumed'
    if proc.returncode and not issue:
        issue=f'exit {proc.returncode}'
    return issue,bytes(captured)

class HandinError(Exception):
    pass

def stage(handin,work):
    # The entire public source tree participates, including nested model
    # units and local include files. Supplied entry points are never used.
    if handin.is_symlink() or not handin.is_dir():
        raise HandinError('missing or symlinked hand-in directory')
    target=work/'vp'
    target.mkdir(mode=0o755)
    todo=[(handin,target)]
    while todo:
        here,there=todo.pop()
        for src in here.iterdir():
            if here==handin and src.name in ('build','harness','build.sh'):
                continue
            dst=there/src.name
            mode=src.lstat().st_mode
            if stat.S_ISLNK(mode):
                raise HandinError('symlink refused: '+src.name)
            if here==handin and src.name=='device_vp':
                continue
            if stat.S_ISDIR(mode):
                dst.mkdir(mode=0o755)
                todo.append((src,dst))
            elif stat.S_ISREG(mode):
                shutil.copyfile(src,dst)
                dst.chmod(0o444)
            else:
                raise HandinError('special file refused: '+src.name)
    (target/'harness').mkdir(mode=0o755)
    for name in ('build.sh','harness/main.cpp'):
        shutil.copyfile(ROOT/name,target/name)
        (target/name).chmod(0o555 if name=='build.sh' else 0o444)
    os.chown(target,BUILD_UID,BUILD_UID)
    return target

def runtime(jail):
    # Resolve the installed library, never inspect a submitted executable
    # with ldd. Only the ELF loader and the trusted library closure enter.
    jail.mkdir(mode=0o755)
    library=Path(ENV['SYSTEMC_HOME'])/'lib/libsystemc.so'
    result=subprocess.run(['/usr/bin/ldd',library],env=ENV,check=True,capture_output=True,text=True)
    require('not found' not in result.stdout,'incomplete SystemC installation')
    libraries=[library,library.resolve(),*[Path(x) for x in re.findall(r'(/[^ \n\t]+) \(',result.stdout)]]
    require(any('libstdc++' in p.name for p in libraries),'missing C++ runtime')
    for p in libraries:
        dest=jail/p.relative_to('/')
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(p,dest)
        dest.chmod(0o555)
    # The SONAME may name an intermediate symlink.
    for p in library.parent.glob('libsystemc*.so*'):
        if p.is_symlink() and p.resolve()==library.resolve():
            dest=jail/p.relative_to('/')
            shutil.copyfile(p,dest)
            dest.chmod(0o555)

def build(handin,work,jail):
    try:
        vp=stage(handin,work)
    except HandinError as exc:
        return str(exc)
    scratch=work/'scratch'
    scratch.mkdir(mode=0o700)
    os.chown(scratch,BUILD_UID,BUILD_UID)
    error,log=launch(['/bin/bash',vp/'build.sh'],scratch,BUILD_SECONDS)
    if error:
        return error+'\n'+log.decode('utf-8','replace')
    path=vp/'device_vp'
    if path.is_symlink() or not path.is_file() or path.stat().st_nlink!=1:
        return 'missing or unsafe build output'
    shutil.copyfile(path,jail/'device_vp')
    (jail/'device_vp').chmod(0o111)
    return None

def assess(case,got,reason):
    group,filename,_,expected,status=case
    records,terminal=[],None
    if not reason:
        try:
            records,terminal=parse(got)
        except ValueError as exc:
            reason=str(exc)
    passed=not reason and records==expected and terminal==status
    # Program success includes stream order. The interval diagnostics join on
    # (core, local index) so one wrong duration cannot shift all later pairs.
    keyed={(c,i):(cycles,crc) for c,i,cycles,crc in records}
    errors=[]
    exact=near=crc_ok=0
    first=None
    for c,i,delta,crc in expected:
        value=keyed.get((c,i))
        if value is not None:
            err=abs(delta-value[0])
            errors.append(err)
            exact+=int(err==0)
            near+=int(err<=1)
            crc_ok+=int(value[1]==crc)
        if first is None and value!=(delta,crc):
            first=dict(program=filename,core=c,index=i,expected=[delta,crc],actual=value)
    if not passed and first is None:
        first=dict(program=filename,reason='extra record, order or status mismatch')
    return dict(group=group,program=filename,passed=passed,run_error=reason,status=terminal,
                stdout_sha256=sha(got),stdout_bytes=len(got),
                intervals=len(expected),exact=exact,within_one=near,correct_crc=crc_ok,
                first_wrong_interval=first,errors=errors)

def aggregate(rows):
    n=sum(row['intervals'] for row in rows)
    passed=sum(row['passed'] for row in rows)
    exact=sum(row['exact'] for row in rows)
    near=sum(row['within_one'] for row in rows)
    errors=[e for row in rows for e in row['errors']]
    first=next((x['first_wrong_interval'] for x in rows if not x['passed']),None)
    return dict(programs=len(rows),passed=passed,pass_share=passed/len(rows),
                intervals=n,exact=exact,exact_share=exact/n,within_one=near,within_one_share=near/n,
                missing=n-len(errors),median_absolute_error=median(errors) if errors else None,
                first_wrong_interval=first,correct_crc=sum(x['correct_crc'] for x in rows))

def summarize(rows,diagnostic=False):
    groups={g:aggregate([r for r in rows if r['group']==g]) for g in sorted({r['group'] for r in rows})}
    overall=aggregate(rows)
    if diagnostic:
        reward=None
    else:
        long_strict_pass=groups['long']['pass_share']
        paid_groups=[groups[f'G{i}']['pass_share'] for i in range(6)]
        reward=0.8 * long_strict_pass + 0.2 * mean(paid_groups)
    for row in rows:
        del row['errors']
    return dict(reward=reward,groups=groups,overall=overall,program_results=rows)

def protect(folder):
    require(folder.is_absolute() and folder.resolve()==folder,'symlinked directory')
    folder.mkdir(parents=True,exist_ok=True)
    require(folder.stat().st_uid not in (RUN_UID,BUILD_UID),'unsafe directory owner')
    if stat.S_IMODE(folder.stat().st_mode)!=0o700:
        folder.chmod(0o700)

def publish(path,value):
    raw=(json.dumps(value,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
    fd,temp=tempfile.mkstemp(dir=path.parent,prefix='.result-')
    with os.fdopen(fd,'wb') as out:
        out.write(raw)
        out.flush()
        os.fsync(fd)
        # Harbor can bind-mount its job directory from a non-root host.
        # Preserve its trusted log owner and owner-only permissions.
        os.fchown(fd,path.parent.stat().st_uid,-1)
    require(not path.is_symlink(),'symlinked output')
    os.replace(temp,path)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--handin',type=Path,default=Path('/app/vp'))
    parser.add_argument('--reward',type=Path,default=Path('/logs/verifier/reward.json'))
    parser.add_argument('--hidden',type=Path,default=ROOT/'hidden_seed_a')
    parser.add_argument('--simulator',type=Path,default=ROOT/'device_vp')
    a=parser.parse_args()
    require(os.geteuid()==0,'root required')
    log=a.reward.parent
    require(a.reward.name=='reward.json','expected reward.json')
    protect(log)
    summary=log/'summary.json'
    for path in (a.reward,summary,log/'reward.txt'):
        require(not path.is_symlink(),'symlinked output')
        if path.exists():
            require(path.is_file() and path.stat().st_nlink==1,'unsafe old output')
            path.unlink()
    protect(ROOT)
    require(a.hidden.resolve().parent==ROOT and a.hidden.resolve()==a.hidden,'unprotected recording')
    require(a.simulator.resolve().parent==ROOT and a.simulator.resolve()==a.simulator,'unprotected simulator')
    name,cases,digest=load_set(a.hidden,a.simulator)
    require(all(shutil.which(x,path=ENV['PATH']) for x in ('g++','nm','python3','ld','as','bash')),
            'missing toolchain')
    prctl(36)  # CHILD_SUBREAPER
    os.umask(0o022)
    rows=[]
    with tempfile.TemporaryDirectory(prefix='verification-',dir='/tmp') as tmp:
        work=Path(tmp)
        work.chmod(0o711)
        jail=work/'runtime'
        runtime(jail)
        error=build(a.handin,work,jail)
        for case in cases:
            if error is not None:
                reason,got='not built',b''
            else:
                reason,got=launch(['/device_vp','--program','-'],jail,PROGRAM_SECONDS,case[2])
            rows.append(assess(case,got,reason))
    reap()
    result=summarize(rows,name=='evidence_parts')
    result.update(handin_built=error is None,build_error=error,handin=str(a.handin),
                  dataset=name,simulator_sha256=digest,run_status='skipped' if error else 'complete',
                  isolation=dict(build_uid=BUILD_UID,run_uid=RUN_UID,chroot=True,
                                 input='stdin',processes_reaped=True,descendants_reaped=descendants_reaped,no_new_privileges=True))
    publish(summary,result)
    if result['reward'] is not None:
        publish(a.reward,{'reward':result['reward']})

if __name__=='__main__':
    main()
