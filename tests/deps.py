from concurrent.futures import ThreadPoolExecutor
import urllib.request as u
import xml.etree.ElementTree as ET
import os, subprocess
def download(link,target):
 if os.path.exists(target): return
 subprocess.run(['curl','--retry','3','-sSLf',link,'-o',target+'.part'],check=True)
 os.rename(target+'.part',target)
def fetch(it):
 g,a,v,*ext=it
 x=(ext[0] if ext else 'jar')
 base='https://dl.google.com/dl/android/maven2/' if g.startswith('androidx') else 'https://repo.maven.apache.org/maven2/'
 path=base+g.replace('.','/')+'/'+a+'/'+v+'/'+a+'-'+v+'.'
 if a=='android-all-instrumented':
  return download(path+'jar', 'sdk/'+a+'-'+v+'.jar') or []
 download(path+x, 'jars/'+a+'.'+x)
 if x=='aar':
  with open('jars/'+a+'.jar','wb') as f: subprocess.run(['unzip','-p','jars/'+a+'.aar','classes.jar'],stdout=f,check=True)
  return []
 pom='tmp/'+a+'.pom'
 download(path+'pom',pom)
 p=ET.parse(pom)
 deps=[]
 for d in p.findall('./{*}dependencies/{*}dependency'):
  get=lambda key:d.findtext('{*}'+key)
  if get('scope') in ('provided','test','system') or get('optional')=='true': continue
  dep=(get('groupId'),get('artifactId'),get('version'),get('type') or 'jar')
  if dep[2] and '$' not in dep[2] and '[' not in dep[2]:
   deps.append(dep)
  else: print('ignored',dep)
 return deps
items=[('org.robolectric','robolectric','4.15.1'),('junit','junit','4.13.2'), ('org.robolectric','android-all-instrumented','15-robolectric-12650502-i7')]
seen=set()
with ThreadPoolExecutor(8) as ex:
 while items:
  batch=[]
  for i in items:
   if i[:2] not in seen and i[1]!='android-all':
    seen.add(i[:2])
    print(i)
    batch.append(i)
  items=[d for deps in ex.map(fetch,batch) for d in deps]
