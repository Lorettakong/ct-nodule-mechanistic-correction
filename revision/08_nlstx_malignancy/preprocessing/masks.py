import csv, json, sys, io, hashlib, time, xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen,Request
import numpy as np,pandas as pd
from scipy.ndimage import label
root=Path(__file__).resolve().parent
import idc_index_data
from idc_index_data._fetch import index_url
import duckdb,pydicom
index=Path(idc_index_data.__file__).parent/'idc_index.parquet'
from urllib.request import urlretrieve
if not (root/'seg.parquet').exists():urlretrieve(index_url('seg_index'),root/'seg.parquet')
q=f"""with m as (select a.*,i.aws_bucket,i.crdc_series_uuid,i.StudyInstanceUID study from 'scaled.csv' a join 'seg.parquet' s on s.segmented_SeriesInstanceUID=a.seriesinstanceuids join '{index}' i on i.SeriesInstanceUID=s.SeriesInstanceUID where s.AlgorithmName='BAMF-Lung-CT-v2')
select * from m where PID in (select PID from m group by PID having count(distinct study_yr)=3)"""
d=duckdb.sql(q).df()
cache=root/'mask-cache';cache.mkdir(exist_ok=True)
def get(url,headers={}):
 for i in range(3):
  try:return urlopen(Request(url,headers=headers),timeout=30).read()
  except Exception:
   if i==2:raise
def measure(r):
 try:
  url='https://'+r.aws_bucket+'.s3.amazonaws.com/'
  file=cache/(r.crdc_series_uuid+'.dcm')
  if not file.exists():
   keys=[e.text for e in ET.fromstring(get(url+'?list-type=2&prefix='+r.crdc_series_uuid+'/')).findall('.//{*}Key')]
   assert len(keys)==1
   file.write_bytes(get(url+keys[0]))
  ds=pydicom.dcmread(file);seg=[s.SegmentNumber for s in ds.SegmentSequence if 'nodule' in str(s.SegmentLabel).lower()]
  assert len(seg)==1, [s.SegmentLabel for s in ds.SegmentSequence]
  n=int(r['Slice number'])
  meta=cache/(r.crdc_series_uuid+'.json')
  if not meta.exists():
   meta.write_bytes(get('https://proxy.imaging.datacommons.cancer.gov/current/viewer-only-no-downloads-see-tinyurl-dot-com-slash-3j3d9jyp/dicomWeb/studies/'+r.study+'/series/'+r.seriesinstanceuids+'/instances?includefield=00200013,00200032,00200037,00280030',{'Accept':'application/dicom+json'}))
  fs=json.loads(meta.read_text());fs.sort(key=lambda f:float(f['00200032']['Value'][2]))
  pos=np.array([float(f['00200032']['Value'][2]) for f in fs]);spacing=np.median(np.diff(pos));assert np.max(abs(np.diff(pos)-spacing))<.03
  ix=[i for i,f in enumerate(fs) if int(f['00200013']['Value'][0])==n];assert len(ix)==1
  sop={f['00080018']['Value'][0]:i for i,f in enumerate(fs)}
  pixels=ds.pixel_array; stack=np.zeros((len(fs),ds.Rows,ds.Columns),dtype=bool)
  for frame,fg in zip(pixels,ds.PerFrameFunctionalGroupsSequence):
   if fg.SegmentIdentificationSequence[0].ReferencedSegmentNumber!=seg[0]:continue
   key=fg.DerivationImageSequence[0].SourceImageSequence[0].ReferencedSOPInstanceUID
   k=sop[key]
   src=np.array(fs[k]['00200037']['Value']).reshape(2,3)
   shared=ds.SharedFunctionalGroupsSequence[0]
   orient=np.array(shared.PlaneOrientationSequence[0].ImageOrientationPatient,float).reshape(2,3)
   origin=np.array(fg.PlanePositionSequence[0].ImagePositionPatient,float)
   dy,dx=map(float,shared.PixelMeasuresSequence[0].PixelSpacing)
   assert np.allclose([dy,dx],fs[k]['00280030']['Value'],atol=.001)
   for direction,dim,step,ax in [(0,ds.Columns,dx,1),(1,ds.Rows,dy,0)]:
    if np.allclose(orient[direction],-src[direction],atol=.001):
     origin+=orient[direction]*(dim-1)*step
     frame=np.flip(frame,axis=ax)
    else: assert np.allclose(orient[direction],src[direction],atol=.001)
   assert np.allclose(origin,fs[k]['00200032']['Value'],atol=.05)
   stack[k]=frame.astype(bool)
  x,y,w,h=[int(r['Bounding box '+s+' (pixels)']) for s in ['x','y','width','height']]
  lab,_=label(stack);sl=lab[ix[0]];patch=sl[y:y+h,x:x+w];ids=np.unique(patch);ids=ids[ids>0]
  if len(ids)!=1:return 'no unique intersecting component',None
  yy,xx=np.where(sl==ids[0]);bx0,bx1,by0,by1=min(xx),max(xx)+1,min(yy),max(yy)+1
  inter=max(0,min(bx1,x+w)-max(bx0,x))*max(0,min(by1,y+h)-max(by0,y));iou=inter/(w*h+(bx1-bx0)*(by1-by0)-inter)
  if iou<.3:return 'box IoU below 0.3',None
  return 'candidate',np.sum(lab==ids[0])*r.dx*r.dy*spacing/1000
 except Exception as e:return type(e).__name__+': '+str(e)[:160],None
with ThreadPoolExecutor(3) as ex:result=list(ex.map(measure,[r for _,r in d.iterrows()]))
d[['status','vol_cm3']]=result
d[['PID','study_yr','status','vol_cm3']].to_csv(root/'mask_audit.csv',index=False)
print(d.status.value_counts().to_string());print('complete',d[d.status=='candidate'].groupby('PID').study_yr.nunique().eq(3).sum())
