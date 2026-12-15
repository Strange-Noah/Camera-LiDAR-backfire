from run import *
import pickle
if __name__=='__main__':
 frames,config,nets,norm=pickle.load(sys.stdin.buffer)
 assert all(c['model']!='T2' for c in config)
 assert all(set(vars(f))==set('x K size ids edge time'.split()) for f in frames)
 result=[]
 for a in config:
  result.append(dict(a=a,trace=replay(frames,a,nets,norm)))
 pickle.dump(result,sys.stdout.buffer,protocol=5)
