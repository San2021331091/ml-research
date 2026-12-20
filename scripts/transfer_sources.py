"""Verified records and source-specific readers for the transfer experiment."""
import hashlib
import re
from pathlib import Path
from urllib.request import urlopen

from pypdf import PdfReader


def asset(path,url,sha):
    path=Path(".cache")/path
    path.parent.mkdir(parents=True,exist_ok=True)
    data=path.read_bytes() if path.exists() else urlopen(url,timeout=120).read()
    if hashlib.sha256(data).hexdigest()!=sha:
        raise ValueError(f"Recheck changed source {path}")
    if not path.exists():
        path.write_bytes(data)
    return path


def smith(record):
    """Smith et al. Tables 1 and 4, methods 2.2 and 2.4. Power maxima excluded."""
    file=asset("north2024.pdf","https://reference-global.com/download/article/10.2478/cttr-2024-0008.pdf",
        "86fed059dc45e83700b151174d4694c4b2f568ef16aa010ec1216e9702123e67")
    pdf=PdfReader(file)
    opened=["iWe","Nord 4","Zumwalt","Renova Zero"]
    closed=["myBlu","NJOY Ace","Solo","JUUL","Vuse Alto","Vuse Alto","Vuse Alto"]
    pages=[
        (closed+["RELX"],[2.4,5,4.8,5,5,2.4,1.8,5],["tobacco"]*8),
        (["PHIX","Glas","BIDI Stick","SBS"]+opened,[5,5,6,2.4]+[4.5]*4,["tobacco"]*8),
        (closed,[2.4,5,4.8,5,5,2.4,1.8],["menthol"]*3+["mint"]+["menthol"]*3),
        (["RELX"]*3+["PHIX","Glas","BIDI Stick","BIDI Stick","SBS"],[5,3,3,5,5,6,6,2.4],
         ["mint","fruit tea","tangy purple","tobacco menthol","menthol","arctic","gold","menthol"]),
        (opened,[4.5]*4,["menthol"]*4)]
    for idx,(devices,nic,flavors) in enumerate(pages):
        text=pdf.pages[16+idx].extract_text()
        lines=[s.strip() for s in text.splitlines() if s.strip()]
        for offset,regime in enumerate(["ISO 20768","Intense"]):
            counts=next(x for x in lines if x.startswith(regime+" puff count")).split("count")[1].split()
            columns=[]
            for analyte in ("Formaldehyde","Acetaldehyde","Acrolein"):
                s=lines[lines.index(analyte+" (µg)")+offset+1]
                if not s.startswith(regime):
                    raise ValueError(s)
                columns.append(re.findall(r"(\d+(?:\.\d+)?)\s*±",s))
            for j,(device,percent,flavor,n,*ys) in enumerate(zip(devices,nic,flavors,counts,*columns,strict=True)):
                pod=device not in {"Solo","SBS"}
                info=dict(source_id="smith2024",lab="Enthalpy Analytical",year=2024,
                    device_type="pod" if pod else "cig-a-like",device_id=device,
                    flavour_id=f"{device} {flavor} {percent}%",flavour_class=flavor,
                    nicotine_form="freebase" if device in {"myBlu","SBS"} else "salt",
                    label_nicotine_pct=percent,puff_profile="square",n_puffs=int(n),
                    puff_duration_s=6 if offset else 3,puff_interval_s=30,puff_volume_ml=110 if offset else 55,
                    protocol="whole pod",locator=f"Table 4 p{205+idx} col{j+1} {regime}",
                    regime_note="85% EOL. Nominal machine settings. Some coils shut off before six seconds. BIDI disposable grouped with pod devices.")
                if device in opened:
                    info.update(pg_fraction=.60,vg_fraction=.40,nicotine_mg_ml=45,
                        coil_resistance_ohm=dict(zip(opened,[1.3,.4,1.2,1.3]))[device],
                        power_w={"Nord 4":12,"Renova Zero":10.5}.get(device))
                yield record(info,ys,["ug/puff"]*3)


def aub(record):
    """AUB results. Never use power measured under a different puff protocol."""
    # 10.1136/tobaccocontrol-2020-056362 Table 1. Reported individual products.
    for i,(device,flavor,pg,nic,res,power,fa,aa) in enumerate([
        ("Ezzy Oval","Berry Cool",51,53.8,1.72,8.94,8.53,57.19),
        ("Ezzy Oval","Mango Lychee",49,75.4,1.91,7.6,5.85,24.72),
        ("Hyde","Cherry Lemonade",19,86.9,1.75,8.28,1.36,5.47),
        ("Puff Bar","Banana ice",50,83.4,1.64,8.67,.41,4.28),
        ("SEA","Mint",44,54.3,2.78,5.03,.95,4.56),
        ("JUUL","Classic Tobacco",35,69.8,1.6,None,.32,1.77)]):
        info=dict(source_id="talih2021",lab="AUB",year=2021,device_type="pod",device_id=device,
            flavour_id=device+" "+flavor,flavour_class=flavor.lower(),power_w=power,
            coil_resistance_ohm=res,pg_fraction=pg/100,vg_fraction=(100-pg)/100,nicotine_mg_ml=nic,
            label_nicotine_pct=5,puff_duration_s=4,n_puffs=15,puff_volume_ml=80 if i<2 else 1000/15,
            protocol="ALVIN",locator=f"Table 1 col{i+1}",regime_note="1 L/min except Ezzy 1.2 L/min. Regulated JUUL power is a range.")
        yield record(info,[fa,aa,"ND"],["ug/session"]*3)
    # 10.1136/tobaccocontrol-2020-056427 Table 1 and emissions methods.
    for i,(pg,nic,fa,aa) in enumerate([(26.2,18.33,.6,.96),(27.6,18.18,.29,.79)]):
        info=dict(source_id="karam2021",lab="AUB",year=2021,device_type="pod",device_id="JUUL",
            flavour_id="Karam unreported",pg_fraction=pg/100,vg_fraction=(100-pg)/100,
            nicotine_mg_ml=nic,coil_resistance_ohm=1.7,puff_duration_s=4,puff_volume_ml=1000/15,
            n_puffs=15,protocol="ALVIN",locator=f"Table 1 col{i+1}",regime_note="1 L/min. Old and new JUUL technology. Power range excluded.")
        yield record(info,[fa,aa,"ND"],["ug/session"]*3)
    # 10.1021/acs.chemrestox.3c00213 Table 1. Exclude power from 6 s experiments.
    for i,(pod,area,fa,aa,ac) in enumerate([("Gem Pod",20,2.8,13,.07),("JC01",8,1.6,4.7,.05),
            ("W01",17,9.5,36,.14),("BLANKZ!",23,.32,2.6,.03),("JUUL",1,.33,4.1,.059)]):
        info=dict(source_id="talih2023",lab="AUB",year=2023,device_type="pod",device_id="JUUL",
            flavour_id="AUB solution" if i<4 else "JUUL OEM",coil_area_mm2=area,
            puff_duration_s=4,puff_volume_ml=100,puff_interval_s=10,n_puffs=15,
            protocol="ALVIN",locator=f"Table 1 {pod}",regime_note="1.5 L/min. Resistance unit in table ambiguous.")
        if i<4:
            info.update(pg_fraction=.3,vg_fraction=.7,nicotine_mg_ml=60,nicotine_form="salt")
        yield record(info,[fa,aa,ac],["ug/session"]*3)


def lu(record):
    # 10.3390/toxics10010008 Table 1 note defines concentration per mL of aerosol.
    for device,values in [("YouMe-2",[.007,.013,.04]),("Suorin Air Plus",[.011,.005,"ND"])]:
        info=dict(source_id="lu2022",year=2022,lab="Lu study",device_id=device,
            device_type="HTP" if device=="YouMe-2" else "pod",n_puffs=100,
            puff_volume_ml=55,puff_duration_s=3,puff_interval_s=30,ambient_temp_c=22,
            flavour_id="unreported" if device=="YouMe-2" else "Passiflora",
            protocol="traps",locator="Table 1 "+device,regime_note="Per mL aerosol, 55 mL/puff. Nominal heater specification excluded.")
        if device=="Suorin Air Plus":
            info.update(coil_resistance_ohm=.7,nicotine_mg_ml=20,nicotine_form="salt",liquid_volume_ml=2)
        row=record(info,values,["ug/puff"]*3)
        for t,x in zip(["formaldehyde","acetaldehyde","acrolein"],values):
            row[t+"_reported_unit"]="ug/mL aerosol"
            row[t+"_conversion"]="multiply by 55 mL/puff"
            if x!="ND":
                row[t]=x*55
        yield row


def davigo(record):
    # The three rows in each condition are genuine measurements. Preserve replicate
    # order for each analyte, without assuming physical pairing across assays.
    import openpyxl
    filename="ntad238_suppl_supplementary_data.xlsx"
    path=asset("PMC11033558/"+filename,"https://pmc-oa-opendata.s3.amazonaws.com/PMC11033558.1/"+filename,
        "6b0618bd27ca5c76f278d65f766f2d590218ca04daef03cc6080373fd6e2fb2b")
    book=openpyxl.load_workbook(path,read_only=True,data_only=True)
    sheet=list(book["Concentrations_product"].values)
    for regime in range(5):
        for col in (range(8,17) if regime==0 else [8]):
            for rep in range(3):
                rows=[base+4*regime+rep for base in (141,161,201,81,61)]
                cells=[sheet[r-1] for r in rows]
                if [r[0] for r in cells]!=["Formaldehyde","Acetaldehyde","Acrolein","NNK","NNN"]:
                    raise ValueError("Workbook rows changed")
                if len({r[1:5] for r in cells})!=1 or any(r[col+13]!=10 for r in cells):
                    raise ValueError("Unmatched operating condition or puff count")
                mode,volume,interval,duration=cells[0][1:5]
                info=dict(source_id="davigo2024",lab="Davigo study",year=2024,device_type="HTP",
                    device_id="IQOS Duo",flavour_id=sheet[0][col],flavour_class="tobacco",
                    puff_volume_ml=volume,puff_duration_s=duration,puff_interval_s=interval,n_puffs=10,
                    protocol="HEETS",locator=f"Concentrations_product {chr(65+col)} rows "+",".join(map(str,rows)),
                    regime_note=f"{mode} replicate {rep+1}. Marginal assays. No matched coil temperature.")
                row=record(info,[r[col] for r in cells[:3]],["ug/session"]*3)
                for t,r in zip(["nnk","nnn"],cells[3:]):
                    row[t]=r[col]
                    row[t+"_reported"]=str(row[t])
                    row[t+"_reported_unit"]=row[t+"_unit"]="ug/session"
                    row[t+"_conversion"]="divide by n_puffs"
                yield row
    book.close()


def ogunwale(record):
    # 10.1021/acsomega.6b00489 Tables 1–3. Reorder AA, AC, FA to FA, AA, AC.
    names=["Classic Tobacco","Magnificent Menthol","Vivid Vanilla","Cherry Crush",
           "eVo Black Diamond","Smooththol","Perfected Vapes/Clearwater","Halo Café Mocha",
           "Halo Menthol Ice","Halo South Classic"]
    means=[[.55,.57,.05],[.62,.49,.24],[.43,.52,.07],[.18,.15,.02],[26.8,63.1,1.6],
           [8.2,23.3,1.9],[40.4,44.8,2.],[15.2,13.3,5.8],[20.1,13.9,2.1],[21.8,15.2,3.1],
           [129.55,22.71,1.22],[386.77,134.3,3.18],[819.81,532.1,16.21]]
    for i,ys in enumerate(means):
        cart=i<4
        j=i if i<10 else 8
        code=f"EC0{j+1}" if cart else f"EL0{j-3}"
        power,voltage=([4.6,3.7] if cart else [9.1,3.7] if i<10 else
                       [[11.7,4.2],[14.7,4.7],[16.6,5.]][i-10])
        info=dict(source_id="ogunwale2017",lab="Ogunwale study",year=2017,
            device_type="cig-a-like" if cart else "tank",device_id="blu" if cart else "EVOD2",
            coil_resistance_ohm=3.0 if cart else 1.5,power_w=power,voltage_v=voltage,
            flavour_id=names[j],flavour_class=["tobacco","menthol","vanilla","cherry"][j] if cart else names[j].lower(),
            nicotine_mg_ml=None if cart else 6,n_puffs=10,n_replicates=3,
            puff_volume_ml=91,puff_duration_s=4,puff_interval_s=30,protocol="Tedlar bags",
            locator=f"Table {2 if i<10 else 3} {code} {power} W",
            regime_note="Two puffs/min. Cartridge nicotine reported as mass only.")
        yield record(info,ys,["ug/session"]*3)


def labstat(record):
    # 10.3389/ftox.2020.586674 Tables 1 and 2. NQ is not a below-LOD observation.
    common=dict(lab="Labstat",device_type="pod",puff_volume_ml=55,puff_duration_s=3,
                puff_interval_s=30,n_puffs=50,puff_profile="square",protocol="ISO 20768")
    # 10.1021/acs.chemrestox.9b00442 §2.1 and Table S3, measured pre-blank mean.
    # S2 compares a prior publication. Do not import it as a new observation.
    info=dict(common,source_id="nicol2020",year=2020,device_id="IS Twilight Tobacco",
        flavour_id="Twilight Tobacco",flavour_class="tobacco",power_w=10,nicotine_mg_ml=5,
        pg_fraction=.36,vg_fraction=.626,water_fraction=.01,liquid_volume_ml=1.95,
        protocol="CRM 81",locator="Table S3 current TT 50 puffs",n_replicates=5,
        regime_note="1 s preactivation. TT coded IS1.0 in text and IS2.0 in supplement. Weight fractions.")
    row=record(info,[2.10,"NQ","BDL"],["ug/session"]*3)
    row["acrolein_lod"]=.464
    yield row
    for code,nic,pg,vg,water,fa,aa,ac in [
        ("ePen2 BT",18,.25,.4822,.25,268,230,346),
        ("ePen3 BT",18,.54,.3422,.10,52.8,"NQ","BDL"),
        ("ePen3 MB Low BA",12,.5425,.3457,.10,179,100.6,"BDL"),
        ("ePen3 MB Medium BA",18,.5473,.335,.10,109.4,"NQ","NQ"),
        ("ePen3 MB High BA",30,.5606,.312,.10,123.3,34.12,"NQ")]:
        info=dict(common,source_id="cunningham2020",year=2020,device_id=code.split()[0],
            flavour_id=code,flavour_class="tobacco" if code.endswith("BT") else "MasterBlend",
            power_w=4.4 if code.startswith("ePen2") else 5.9,nicotine_mg_ml=nic,
            pg_fraction=pg,vg_fraction=vg,water_fraction=water,ambient_temp_c=22,
            locator="Table 2 "+code,regime_note="Weight fractions. PG includes flavors and benzoic acid.")
        row=record(info,[fa,aa,ac],["ng/puff"]*3)
        if ac=="BDL":
            row["acrolein_lod"]=9.28
        yield row
    # 10.1038/s41598-022-19761-w Table 3, methods. Rated power 6.5 ± 0.5 W.
    for nic,fa,aa in [(57,.04,.10),(18,.07,"<LOQ")]:
        info=dict(common,source_id="pinto2022",year=2022,device_id="ePod1.0",
            flavour_id=f"Berry Blast BB{nic}",flavour_class="berry",power_w=6.5,
            pg_fraction=.5,vg_fraction=.5,nicotine_mg_ml=nic,nicotine_form="salt",
            liquid_volume_ml=1.9,locator=f"Table 3 BB{nic}",regime_note="PG/VG base ratio by weight. Rated power.")
        yield record(info,[fa,aa,"<LOQ"],["ug/puff"]*3)
    # 10.1021/acsomega.6c11058 Table 3 and §2.2.3. The HTP protocol is separate.
    info=dict(common,source_id="hlekelele2026",year=2026,device_id="VEEV Now",
        flavour_id="Ultra Mint",flavour_class="mint",n_replicates=3,
        locator="Table 3 VEEV Now",regime_note="Disposable grouped with pods. Nominal 55 mL puff.")
    row=record(info,[.298,.206,"<LOD"],["ug/puff"]*3)
    row["acrolein_reported"]="<0.017"
    row["acrolein_lod"]=.017*55/100
    for t in ["formaldehyde","acetaldehyde","acrolein"]:
        row[t+"_reported_unit"]="ug/100 cm3"
        row[t+"_conversion"]="multiply by 55/100"
        if row[t] is not None:
            row[t]*=55/100
    yield row


def talih_juul(record):
    # 10.1136/tobaccocontrol-2018-054616 Table 1. Use liquid composition, not aerosol.
    info=dict(source_id="talih2019",year=2019,lab="AUB",device_type="pod",device_id="JUUL",
        flavour_id="JUUL Tobacco",flavour_class="tobacco",pg_fraction=.33,vg_fraction=.67,
        nicotine_mg_ml=68.6,coil_resistance_ohm=1.66,n_puffs=15,puff_duration_s=4,
        protocol="JUUL 15 puffs",locator="Table 1 JUUL",regime_note="Volume fractions. Maximum power excluded.")
    yield record(info,[.56,6.05,"ND"],["ug/session"]*3)


def mallock(record):
    # 10.1007/s00204-020-02716-3 Table 1. Only the first two columns report these assays.
    for pod,nic,pg,vg,ys in [("initial",17.20,.260,.568,[112,76,13]),
                            ("modified 18",17.69,.244,.558,[11,12,7])]:
        info=dict(source_id="mallock2020",lab="Mallock lab B",year=2020,device_type="pod",
            device_id="JUUL",flavour_id="Rich Tobacco "+pod,flavour_class="tobacco",
            pg_fraction=pg,vg_fraction=vg,nicotine_mg_ml=nic,density_mg_ml=1160,
            puff_volume_ml=55,puff_duration_s=3,puff_interval_s=30,puff_profile="square",
            n_puffs=160,n_replicates=4,protocol="CRM 81",locator="Table 1 "+pod,
            regime_note="First 160 puffs. Weight fractions. Matched by product, not individual pod.")
        yield record(info,ys,["ng/puff"]*3)
