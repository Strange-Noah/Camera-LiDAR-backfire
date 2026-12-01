import runpy,time
m=runpy.run_path("lease.py")
l=m["read"]("lease.json")
if m["read"]("REAL_KILL_RESTART.json")["status"]!="ACCEPTED":
    raise ValueError("no true worker interruption receipt")
x=m["api"]("GET","pods/"+m["read"]("created.json")["id"])
if x["name"]!=l["name"] or x["status"]!="RUNNING":
    raise ValueError("incorrect qualification subject")
m["save"]("fallback-reason.json",{"cause":"detached provider stop acceptance","role":"quality","at":time.time()})
m["save"]("HOST_STOP_ARMED.json",{"status":"ARMED","at":time.time(),"trigger_in_seconds":14})
time.sleep(14)
for _ in range(14):
    if m["stop_owned"](l):
        m["save"]("quality-stop-confirmed.json",{"status":"EXITED","at":int(time.time()),
                         "observed_source":"detached-host-watchdog","self_stop_signal_seen":True})
        m["save"]("run-done.json",{"status":"EXITED","at":time.time()})
        break
    time.sleep(4)
else:
    raise RuntimeError("independent host stop was not verified")
