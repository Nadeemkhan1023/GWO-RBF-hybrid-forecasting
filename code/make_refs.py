"""Build Nature-style references for the citation keys used in manuscript_draft.md (metadata from Crossref)."""
import re, sys, json, time, requests
from pathlib import Path
M = Path(__file__).resolve().parents[1] / "manuscript"
KEYS = {
 "Alkhayat2021":"10.1016/j.egyai.2021.100060","Mellit2021":"10.1016/j.renene.2021.02.166","Bashir2025":"10.1016/j.renene.2024.122055",
 "AbouHouran2023":"10.1016/j.apenergy.2023.121638","Hong2019":"10.1016/j.apenergy.2019.05.044","Yildiz2021":"10.1016/j.enconman.2020.113731",
 "Ma2022":"10.1016/j.apenergy.2022.119608","Duan2021":"10.1016/j.energy.2020.118980","Karijadi2023":"10.1016/j.renene.2023.119357",
 "Altan2021":"10.1016/j.asoc.2020.106996","Markovics2022":"10.1016/j.rser.2022.112364","Tahir2024":"10.1016/j.rser.2024.114581",
 "Hanifi2024":"10.1016/j.renene.2023.119700","Karamichailidou2021":"10.1016/j.renene.2020.10.020","Sideratos2012RBF":"10.1109/tpwrs.2012.2187803",
 "Feng2025":"10.1016/j.asoc.2025.113418","Mirjalili2014":"10.1016/j.advengsoft.2013.12.007","Zhang2021VMD":"10.1016/j.knosys.2021.107297",
 "Ma2019FTDGM":"10.1016/j.energy.2019.04.096","Long2020GWOCS":"10.1016/j.enconman.2019.112243","NadimiShahraki2021":"10.1016/j.eswa.2020.113917",
 "Yu2021OBL":"10.1016/j.knosys.2021.107139","Rahmani2024":"10.1166/jno.2024.3569","Reka2018":"10.1016/j.rser.2018.03.089",
 "Kuzlu2014":"10.1016/j.comnet.2014.03.029","Zeadally2020":"10.1016/j.rser.2020.109901","Mahmood2015":"10.1016/j.comnet.2014.12.016",
 "Hayakawa2017":"10.1109/twc.2017.2739140","Shubhi2016":"10.1109/tvt.2016.2536142","Samuel2019":"10.1109/tsp.2019.2899805",
 "He2020OAMP":"10.1109/tsp.2020.2976585","Khani2020":"10.1109/twc.2020.2996144","Pratik2021REMIMO":"10.1109/tsp.2020.3045199",
 "Qayyum2014":"10.1109/ICSPCS.2014.7021117","Jiao2021":"10.1109/tgcn.2020.3029120","Jiao2022":"10.1109/tvt.2022.3186034",
 "Wan2014":"10.1109/tpwrs.2013.2287871","Quan2014":"10.1109/tnnls.2013.2276053","Khodayar2019":"10.1109/tste.2018.2844102",
 "Chen2022GWO":"10.1109/tec.2021.3121650","Krunz2023":"10.1109/tcomm.2023.3267852","Yang2018":"10.1109/tcsii.2017.2736069",
 "Bai2025":"10.1109/twc.2024.3516738","Liao2024":"10.1109/twc.2023.3330816","Gao2024":"10.1109/twc.2023.3283275","Hu2023":"10.1109/twc.2023.3272525",
 "Zhang2022":"10.1109/tcomm.2022.3163779","Park2021":"10.1109/tsp.2021.3110655","Kim2018":"10.1109/tcomm.2018.2829747","He2025":"10.1109/tii.2025.3609220",
 "Du2020":"10.1109/twc.2019.2963830","Sorour2011":"10.1109/tnet.2010.2091652","Zhu2020":"10.1109/tcomm.2020.2982625",
 "Mirjalili2016":"10.1016/j.advengsoft.2016.01.008",
}
DATASETS = {
 "KaggleSolar": "Jethani, A. Solar power generation data. *IEEE DataPort* https://doi.org/10.21227/r61r-rz14 (2020) [TODO: verify year]; also *Kaggle* https://www.kaggle.com/datasets/anikannal/solar-power-generation-data.",
 "KaggleWind": "Erisen, B. Wind turbine SCADA dataset. *Kaggle* https://www.kaggle.com/datasets/berkerisen/wind-turbine-scada-dataset (2019) [TODO: verify uploader name and year on the Kaggle page].",
}
ABBR = {"Renewable Energy":"Renew. Energy","Applied Energy":"Appl. Energy","Energy":"Energy","Energy Conversion and Management":"Energy Convers. Manag.",
 "Renewable and Sustainable Energy Reviews":"Renew. Sustain. Energy Rev.","Applied Soft Computing":"Appl. Soft Comput.","Knowledge-Based Systems":"Knowl.-Based Syst.",
 "Expert Systems with Applications":"Expert Syst. Appl.","Advances in Engineering Software":"Adv. Eng. Softw.","Energy and AI":"Energy AI",
 "Computer Networks":"Comput. Netw.","IEEE Transactions on Power Systems":"IEEE Trans. Power Syst.","IEEE Transactions on Signal Processing":"IEEE Trans. Signal Process.",
 "IEEE Transactions on Wireless Communications":"IEEE Trans. Wirel. Commun.","IEEE Transactions on Vehicular Technology":"IEEE Trans. Veh. Technol.",
 "IEEE Transactions on Green Communications and Networking":"IEEE Trans. Green Commun. Netw.","Journal of Nanoelectronics and Optoelectronics":"J. Nanoelectron. Optoelectron.",
 "Neurocomputing":"Neurocomputing","IEEE Transactions on Neural Networks and Learning Systems":"IEEE Trans. Neural Netw. Learn. Syst.",
 "IEEE Transactions on Sustainable Energy":"IEEE Trans. Sustain. Energy","IEEE Transactions on Energy Conversion":"IEEE Trans. Energy Convers.",
 "IEEE Transactions on Communications":"IEEE Trans. Commun.","IEEE Transactions on Industrial Informatics":"IEEE Trans. Ind. Inform.",
 "IEEE/ACM Transactions on Networking":"IEEE/ACM Trans. Netw.","IEEE Transactions on Circuits and Systems II: Express Briefs":"IEEE Trans. Circuits Syst. II Express Briefs"}
# Records whose Crossref metadata are incomplete (taken from the published PDF)
OVERRIDE = {"10.1109/tvt.2016.2536142": dict(volume="66", page="433-442", year=2017)}

KEEP = {"Chongqing", "China", "Internet", "Things", "Gaussian", "Bayesian", "Kalman", "Raspberry", "Pi", "Correntropy", "Germany"}


def sentence_case(t):
    """Nature style: only the first word (and proper nouns/acronyms) capitalised; hyphen parts handled separately."""
    def low(part):
        core = re.sub(r"[^A-Za-z]", "", part)
        if core and core[0].isupper() and (core[1:].islower() or len(core) == 1) and core not in KEEP:
            i = next(k for k, ch in enumerate(part) if ch.isalpha())
            return part[:i] + part[i].lower() + part[i + 1:]
        return part
    words, out = t.split(" "), []
    for i, w in enumerate(words):
        parts = w.split("-")
        if i == 0:
            parts = [parts[0]] + [low(p) for p in parts[1:]]
        else:
            parts = [low(p) for p in parts]
        out.append("-".join(parts))
    return " ".join(out)


def fmt(m):
    if m["DOI"].lower() in OVERRIDE:
        o = OVERRIDE[m["DOI"].lower()]; m = dict(m, volume=o["volume"], page=o["page"]); m["issued"] = {"date-parts": [[o["year"]]]}
    au = m.get("author", [])
    names = [f"{a.get('family','')}, {' '.join(x[0]+'.' for x in re.split(r'[ -]', a.get('given','')) if x)}" for a in au]
    A = names[0] + " et al." if len(names) > 5 else (", ".join(names[:-1]) + " & " + names[-1] if len(names) > 1 else names[0])
    title = sentence_case((m.get("title") or [""])[0].rstrip("."))
    j = (m.get("container-title") or [""])[0]; y = m["issued"]["date-parts"][0][0]
    if m.get("type") == "proceedings-article":
        return f"{A} {title}. In *{j}* {m.get('page','')} (IEEE, {y}). https://doi.org/{m['DOI']}"
    pg = m.get("page") or m.get("article-number", "")
    vol = m.get("volume", "")
    if not vol or pg in ("1-1", ""):
        return f"{A} {title}. *{ABBR.get(j, j)}* [TODO: volume, pages - early-access record in Crossref] ({y})."
    return f"{A} {title}. *{ABBR.get(j, j)}* **{vol}**, {pg} ({y})."

out = {}
for k, d in KEYS.items():
    r = requests.get(f"https://api.crossref.org/works/{d}", params={"mailto": "research-lit-search@example.org"}, timeout=60)
    out[k] = dict(doi=d, ref=fmt(r.json()["message"]), first_author=r.json()["message"]["author"][0]["family"]); time.sleep(0.2)
for k, v in DATASETS.items(): out[k] = dict(doi="", ref=v, first_author="")
json.dump(out, open(M / "references.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for k, v in out.items(): print(k, "|", v["first_author"], "|", v["ref"][:150])
