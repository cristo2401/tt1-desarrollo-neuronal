import xml.etree.ElementTree as ET
from galaxy52r2.common import TECH,put

def main():
    records={};skipped=set()
    for name in ('regression_verified.xml','cuda_regression.xml'):
        root=ET.parse(TECH/name).getroot()
        for t in root.iter('testcase'):
            key=(t.attrib.get('classname',''),t.attrib['name'])
            assert t.find('failure') is None and t.find('error') is None,key
            if t.find('skipped') is not None:skipped.add(key)
            else:records[key]=name
    result=dict(passed_unique=len(records),cuda_passed=sum(v=='cuda_regression.xml' for v in records.values()),
                skipped_uncovered=len(skipped-set(records)),sources=['regression_verified.xml','cuda_regression.xml'],
                initial_harness_failure='historical spawn test needed parent namespace on PYTHONPATH; no historical source edited')
    put(TECH/'verification_final.json',result);print(result)

if __name__=='__main__':main()
