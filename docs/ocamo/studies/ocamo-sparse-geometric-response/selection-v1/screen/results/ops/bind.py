from lookup_assets import *
import ast,io
def index():
 t=ast.parse((Path(os.environ['CONTROL_ROOT'])/'V0.1/control.py').read_text())
 d={u.targets[0].id:ast.literal_eval(u.value) for u in t.body if isinstance(u,ast.Assign) and isinstance(u.targets[0],ast.Name) and u.targets[0].id in ['archive','control_sha']}
 return json.loads(get(d['archive']+'control/assets-index-v2.json',d['control_sha']))['objects'],d['control_sha']
