from cloud import *
root='projects/ocamo/sparse-geometric-response/'
def ls(k,pattern=None):
 import re
 a=s.list_objects_v2(Bucket=B,Prefix=k,Delimiter='/')
 ns=[z['Prefix'][len(k):]for z in a.get('CommonPrefixes',[])]+[z['Key'][len(k):] for z in a.get('Contents',[])]
 if pattern:ns=[n for n in ns if re.search(pattern,n,re.I)]
 print(k.split('/')[-2],len(ns),ns[:50])
