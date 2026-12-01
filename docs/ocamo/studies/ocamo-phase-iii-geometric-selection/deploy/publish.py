import argparse, base64, concurrent.futures, hashlib, json, subprocess
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError

parser=argparse.ArgumentParser()
parser.add_argument("root",type=Path)
parser.add_argument("parent")
parser.add_argument("message")
parser.add_argument("paths",nargs="+")
opts=parser.parse_args()
token=subprocess.check_output(["gh","auth","token"],text=True).strip()
base="https://api.github.com/repos/Strange-Noah/Camera-LiDAR-backfire"
headers={"Authorization":"Bearer "+token,"Accept":"application/vnd.github+json","User-Agent":"OCaMo-GitHub-archive",
         "Content-Type":"application/json"}
branch="heads/noah/ocamo-experiments"

def ask(method,path,data=None,kind=None):
    h=headers if kind is None else headers|{"Accept":kind}
    r=Request(base+path,method=method,headers=h,data=json.dumps(data).encode() if data is not None else None)
    try:
        with urlopen(r,timeout=75) as reply:
            raw=reply.read()
    except HTTPError as e:
        print("GitHub",method,path,e.code,e.read(800).decode(errors="replace"))
        raise
    return raw if kind else json.loads(raw)

ref=ask("GET","/git/ref/"+branch)
assert ref["object"]["sha"]==opts.parent
base_tree=ask("GET","/git/commits/"+opts.parent)["tree"]["sha"]
files={name:(opts.root/name).read_bytes() for name in opts.paths}
def blob(v):
    name,data=v
    oid=hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest()
    try:
        text=data.decode()
    except UnicodeDecodeError:
        text=None
    if text is not None and len(data)<=2_000_000:
        return {"path":name,"mode":"100644","type":"blob","content":text},oid
    remote=ask("POST","/git/blobs",{"content":base64.b64encode(data).decode(),"encoding":"base64"})["sha"]
    assert remote==oid
    return {"path":name,"mode":"100644","type":"blob","sha":remote},oid
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
    results=list(pool.map(blob,files.items()))
tree=ask("POST","/git/trees",{"base_tree":base_tree,"tree":[pair[0] for pair in results]})["sha"]
commit=ask("POST","/git/commits",{"message":opts.message,"tree":tree,"parents":[opts.parent]})["sha"]
assert ask("PATCH","/git/refs/"+branch,{"sha":commit,"force":False})["object"]["sha"]==commit
assert ask("GET","/git/ref/"+branch)["object"]["sha"]==commit
diff=ask("GET","/commits/"+commit)
assert set(files)=={x["filename"] for x in diff["files"]}
def verify(v):
    path,expected=v
    blob=ask("GET","/contents/"+path+"?ref="+commit,kind="application/vnd.github.raw+json")
    sha=hashlib.sha256(blob).hexdigest()
    assert sha==hashlib.sha256(expected).hexdigest(),path
    return {"path":path,"sha256":sha,"bytes":len(blob)}
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
    reads=list(pool.map(verify,files.items()))
print(json.dumps({"commit":commit,"verified":reads},indent=2))
