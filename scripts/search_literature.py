"""Reproducible PubMed searches. Cache the XML locally. Share citation metadata only."""
import argparse
import json
import gzip
import http.client
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from xml.etree import ElementTree as ET

import pandas as pd


def terms(text):
    return "("+" OR ".join(f'"{s}"[tiab]' for s in text.split("|"))+")"


PRODUCT = terms("e-cigarette*|electronic cigarette*|heated tobacco|electronic nicotine delivery|vaping")
YIELD = terms("formaldehyde|acetaldehyde|acrolein|carbonyl*|nitrosamine*")
METHOD = terms("machine learning|neural network*|random forest*|multitask|multi-task|hierarchical model*|artificial intelligence|deep learning|conformal prediction|predictive model*|gradient boosting|predicting")
ENDPOINT = terms("emission*|aerosol*|yield*|puff*")
URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
EXPANDED = re.compile(
    r"regression|predict\w*|multivari\w*|neural network\w*|deep learning|mixed.effects?|"
    r"partial least squares|classifi\w*|tree.based|XGBoost|CatBoost|gaussian process\w*|"
    r"multitask|multi-task|machine learning|random forest|conformal prediction|"
    r"gradient boost|hierarchical model|physic[s-]+inform",re.I)


def fetch(file, action, **params):
    if not file.exists():
        for attempt in range(3):
            try:
                req=Request(URL+action+".fcgi?"+urlencode(dict(db="pubmed",**params)),headers={"Accept-Encoding":"gzip"})
                time.sleep(.75)
                with urlopen(req,timeout=55) as r:
                    data = r.read()
                    if r.headers.get("Content-Encoding")=="gzip":
                        data=gzip.decompress(data)
                if action=="efetch":
                    ET.fromstring(data)
                else:
                    json.loads(data)
                file.write_bytes(data)
                break
            except (OSError, ValueError, ET.ParseError, http.client.HTTPException, EOFError):
                if attempt==2:
                    raise
                time.sleep(3+attempt*2)
    return file.read_bytes()


def search(until):
    dest=Path("docs/review")
    dest.mkdir(exist_ok=True, parents=True)
    cache=Path(".cache")/("pubmed-"+until)
    cache.mkdir(exist_ok=True, parents=True)
    queries, ids={},set()
    for key, qry in [("models", METHOD), ("measurements", YIELD)]:
        q=f"{PRODUCT} AND {ENDPOINT} AND {qry} AND 1900/01/01:{until.replace('-', '/')}[dp]"
        obj=json.loads(fetch(cache/(key+".json"),"esearch",term=q,retmode="json",retmax=9999))["esearchresult"]
        if len(obj["idlist"])!=int(obj["count"]):
            raise ValueError("Incomplete query")
        queries[key]={"query":q,"retrieved":int(obj["count"]),"pmids":obj["idlist"],"warnings":obj.get("warninglist")}
        ids.update(obj["idlist"])
        print(key,obj["count"],flush=True)
        time.sleep(.5)
    ids=sorted(ids)
    (dest/"search.json").write_text(json.dumps(dict(endpoint=URL,until=until,queries=queries,unique=len(ids)),indent=2),encoding="utf8")

    def batch(i):
        data=fetch(cache/f"records-{i}.xml","efetch",id=",".join(ids[i:i+20]),retmode="xml")
        rows=[]
        for article in ET.fromstring(data):
            pmid=article.findtext(".//PMID")
            item=article.find(".//ArticleTitle")
            title="".join(item.itertext()) if item is not None else article.findtext(".//BookTitle","")
            abstract=" ".join("".join(a.itertext()) for a in article.findall(".//AbstractText"))
            s=(title+" "+abstract).lower()
            # Descendant search can accidentally attribute a reference's DOI or PMCID.
            ids_path="./PubmedData/ArticleIdList/ArticleId"
            rows.append(dict(pmid=pmid,pmcid=article.findtext(ids_path+"[@IdType='pmc']"),
                doi=article.findtext(ids_path+"[@IdType='doi']"),title=title,
                targets=bool(re.search(r"carbonyl|aldehyde|acrolein|nitrosamine|\bnn[kn]\b",s)),
                methods=bool(re.search(r"machine learning|neural network|random forest|multi.?task|deep learning|predictive model|regression model|physic[s-]+inform|conformal prediction|gradient boost|hierarchical model",s)),
                experimental=bool(re.search(r"puff|watt|voltage|coil|power setting|power output",s)),
                expanded=bool(EXPANDED.search(s)),has_abstract=bool(abstract.strip()),
                models=pmid in queries["models"]["pmids"],measurements=pmid in queries["measurements"]["pmids"]))
        print(i,len(rows),flush=True)
        return rows

    with ThreadPoolExecutor(max_workers=2) as pool:
        chunks=list(pool.map(batch,range(0,len(ids),20)))
    df=pd.DataFrame([r for chunk in chunks for r in chunk])
    if set(df.pmid)!=set(ids):
        raise RuntimeError("PubMed abstract retrieval incomplete")
    df.sort_values(["targets","methods","experimental","title"],ascending=False).to_csv(dest/"screen.csv",index=False)
    dispositions(df,dest)
    print("Unique records",len(df))


def dispositions(df,dest):
    """Apply recorded decisions only to their original PMIDs. Flag additions for review."""
    reasons=pd.read_csv(dest/"decisions.csv",dtype=str)
    if reasons.pmid.duplicated().any():
        raise ValueError("Duplicate screening decision")
    out=df.merge(reasons,how="left",on="pmid",validate="one_to_one")
    flagged=out.models | (out.targets & out.expanded)
    out.loc[flagged & out.reason.isna(),"decision"]="review needed"
    out["decision"]=out.decision.fillna("no method flag")
    out["method_flag"]=flagged
    out["reason"]=out.reason.fillna("")
    out.sort_values("pmid").to_csv(dest/"screened.csv",index=False)
    print(out.decision.value_counts().to_dict())


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--until",default="2026-12-17")
    p.add_argument("--seed",type=int,default=0,help="Search order is deterministic")
    search(p.parse_args().until)
