"""Python 3.12 sidecar for the real process. Record inclusive wall times only, never arguments."""
import sys, time, os, json, atexit
def setup():
    entered=time.time()
    names={'run.py':{'__init__','inspect_frame','proxy','peaks','temporal','move','experiment','emit'},
           'inputs.py':{'download','restore'},'diagnostic.py':{'audit','solve','delta_loss'},
           'check_design.py':{'scores','medoid'}}
    mon=sys.monitoring
    slot=mon.PROFILER_ID
    mon.use_tool_id(slot,'pilot timings')
    starts={}
    rows={}
    def start(code,offset):
        filename=os.path.basename(code.co_filename)
        key=code.co_name
        if key not in names.get(filename,()):return mon.DISABLE
        if code not in starts:
            mon.set_local_events(slot,code,mon.events.PY_RETURN)
        starts[code]=(filename+'.'+key,time.perf_counter_ns())
    def end(code,offset,result):
        now=time.perf_counter_ns()
        k,t=starts[code]
        rows.setdefault(k,[]).append((now-t)*1e-9)
    def finish():
        mon.set_events(slot,0)
        rows['process_s']=time.time()-entered
        with open(os.environ['SGR_TIMES'],'x') as f:json.dump(rows,f,sort_keys=True)
    atexit.register(finish)
    mon.register_callback(slot,mon.events.PY_START,start)
    mon.register_callback(slot,mon.events.PY_RETURN,end)
    mon.set_events(slot,mon.events.PY_START)
if 'SGR_TIMES' in os.environ:setup()
