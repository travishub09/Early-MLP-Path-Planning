"""Recover numeric manuscript results from source JSON and verify underlying sufficient statistics."""
from pathlib import Path
import hashlib
import json
import math

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
ledger = []
def read(path):
    return json.loads((ROOT / path).read_text())

def add(section, arm, metric, path, pointer, factor=1):
    value = read(path)
    for key in pointer.strip("/").split("/"):
        value = value[int(key)] if isinstance(value, list) else value[key]
    row = dict(section=section, arm=arm, metric=metric, value=value*factor,
               source=str(path), pointer=pointer, multiplier=factor)
    ledger.append(row)
    return row["value"]

def near(a, b):
    if not math.isclose(a,b,rel_tol=2e-6,abs_tol=2e-7):
        raise ValueError(f"Aggregate mismatch: {a} versus {b}")

def setup():
    for model, path in [("Mistral","configs/mistral-planner-phased.json"),("Qwen","configs/planner-pilot.json"),("SmolLM3","configs/smollm3-planner.json")]:
        for stage in ["copy_tokens","scheduled_tokens"] + ([] if model=="Mistral" else ["e2e_tokens_per_budget"]):
            add("Table 1",model,stage,path,"/"+stage)
    for budget in [50,40,30,20]:
        family="phased" if budget>=40 else "lower"
        path=f"results/mistral--mistral-{family}-v1/raw/budget-{budget}/evaluation.json"
        if "lineage_e2e_tokens" in read(path):
            add("Table 1",f"Mistral NT-{budget}","cumulative E2E tokens",path,"/lineage_e2e_tokens")
    for model, path, pointer in [("Mistral","results/mistral--mistral-comparisons-v1/raw/prefix-2-prompt-64/budget-50/documents/planner.json","/predictor_parameters"),("Qwen","results/planner--planner-v1/raw/autoregressive/budget-50/training.json","/accounting/parameters"),("SmolLM3","results/smollm3--planner-v1/raw/autoregressive/budget-50/training.json","/accounting/parameters")]:
        add("Section 3",model,"Planner parameters",path,pointer)
    for model in ["mistral","qwen","smollm3"]:
        for task in ["gsm8k","mmlu"]:
            if model=="qwen" and task=="mmlu":continue
            path=(f"results/{model}--nt50-{task}-matched-v2/" if model!="qwen" else "results/qwen--nt50-gsm8k-math-calibration-v1/")
            add("Section 6",model+" "+task,"Confirmation retention",path+"confirmation.json","/retention",100)
            if model!="qwen":
                ptr="/paired/dense/ci95"
            else:
                ptr="/comparisons/dense/paired_delta/ci95"
            for idx in [0,1]:
                add("Table 5",model+" "+task+" calibrated","Paired delta CI",path+"summary.json",ptr+"/"+str(idx),100)
    for model in ["qwen","mistral"]:
        for task in ["gsm8k","mmlu"]:
            for idx in [0,1]:
                add("Table 5",model+" "+task+" original","Paired delta CI",f"results/{model}--nt50-reasoning-v1/summary.json",f"/{task}/50/metrics/paired/ci95/{idx}",100)

def curves():
    data = read("docs/figures/planner-perplexity/budget-trained-points.json")
    for model, series in data.items():
        for r in series:
            arm = f"{model}, {r['seed']}, NT-{r['target']}"
            path = r["source"]
            docs = read(r["per_document_source"])
            n = sum(x["tokens"] for x in docs)
            assert len({x["document"] for x in docs}) == 63
            for key,field in [("dense","teacher_nll"),("student","student_nll")]:
                near(math.exp(sum(x[field] for x in docs)/n),read(path)["overall"][key+"_perplexity"])
            near(sum(x["tokens"]*x["routed_kept"] for x in docs)/n,read(path)["overall"]["routed_kept"])
            overall=read(path)["overall"]
            near(overall["student_perplexity"]/overall["dense_perplexity"]-1,overall["relative_ppl_increase"])
            near(r["relative_increase"],overall["relative_ppl_increase"])
            for field in ["dense_perplexity","student_perplexity","tokens","top1_agreement","routed_kept","relative_ppl_increase","relative_ppl_increase_ci95/0","relative_ppl_increase_ci95/1"]:
                add("Table 2",arm,field,path,"/overall/"+field,100 if field.startswith(("relative","routed","top1")) else 1)
    path="results/mistral--exact-systems-v1/quality-summary.json"
    for budget in (50,40,30,20):
        row=read(path)[f"threshold-{budget}"]
        for field in ["relative_ppl_increase","retention"]:
            add("Figure 2",f"Observed magnitude, {budget}",field,path,f"/threshold-{budget}/values/{row['columns'].index(field)}",100)

def baselines():
    base="results/mistral--mistral-comparisons-v1/raw/"
    for prefix,prompt in [(2,64),(2,512),(2,1024),(2,0),(20,0)]:
        for budget in (50,40):
            for arm in (["planner","neuro","griffin"] if prompt else ["planner","neuro"]):
                f=(f"long-prompt-v1/prompt-{prompt}/{arm}-{budget}.json" if prompt>=512
                   else f"prefix-{prefix}-prompt-{prompt}/budget-{budget}/documents/{arm}.json")
                for field in ("relative_ppl_increase","routed_kept"):
                    add("Table 3" if prompt else "Section 5.1",f"{prefix} dense, {prompt} prompt, {budget}, {arm}",field,base+f,"/overall/"+field,100)
    for arm in ["dense","griffin-50","neuro-50","griffin-40","neuro-40","planner-50","planner-40","planner-30","planner-20"]:
        folder="hellaswag"
        if arm.startswith("planner"):
            folder+=("-lower-v1" if arm[-2:] in ["20","30"] else "-matched-v1")+"/evaluation"
        f=base+folder+"/"+arm
        scores=[json.loads(l) for l in (ROOT/(f+"-examples.jsonl")).read_text().splitlines()]
        assert len({r["id"] for r in scores})==10042
        near(sum(x["accuracy_normalized"] for x in scores)/len(scores), read(f+".json")["accuracy_normalized"])
        for field in ["accuracy_normalized","suffix_kept"]:
            add("Table 4",arm,field,f+".json","/"+field,100)
    for folder,pairs in [("matched",["planner-50-vs-dense","planner-40-vs-dense"]),("lower",["planner-20-vs-griffin-50"])]:
        for pair in pairs:
            for field in ["gap_percentage_points","ci95_percentage_points/0","ci95_percentage_points/1"]:
                add("Section 5.1",pair,field,base+f"hellaswag-{folder}-v1/results.json",f"/paired/{pair}/{field}")

def reasoning():
    for model in ("mistral","qwen","smollm3"):
        for task in ("gsm8k","mmlu"):
            folder=Path("reasoning")/model/task
            metrics={}
            for arm in ["dense","nt50","calibrated"]:
                if model=="qwen" and task=="mmlu" and arm=="calibrated":continue
                rows=[json.loads(l) for l in (ROOT/folder/(arm+".jsonl")).read_text().splitlines()]
                n=len(rows)
                assert len({x["id"] for x in rows})==n==(1319 if task=="gsm8k" else 14042)
                acc=sum(x["accuracy"] for x in rows)/n
                keep=sum(x["kept_sum"] for x in rows)/sum(x["scored_executions"] for x in rows)
                if model!="qwen":
                    path=f"results/{model}--nt50-{task}-matched-v2/summary.json"
                    a=f"/arms/{arm}/accuracy"; k=f"/arms/{arm}/retention"
                elif arm=="calibrated":
                    path="results/qwen--nt50-gsm8k-math-calibration-v1/summary.json"
                    a="/strict_accuracy/value"; k="/test/retention"
                else:
                    path="results/qwen--nt50-reasoning-v1/summary.json"
                    a=f"/{task}/50/metrics/{'planner' if arm=='nt50' else arm}/value"; k=f"/{task}/50/realized_retention" if arm!="dense" else None
                ident=f"{model} {task} {arm}"
                near(acc,add("Table 5",ident,"accuracy",path,a,100)/100)
                if k:near(keep,add("Table 5",ident,"retention",path,k,100)/100)
                else:near(keep,1)
                metrics[arm]=acc
            output={arm:100*(v-metrics["dense"]) for arm,v in metrics.items()}
            if "calibrated" in metrics:output["percent_gap_recovered"]=100*(metrics["calibrated"]-metrics["nt50"])/(metrics["dense"]-metrics["nt50"])
            for name,v in output.items():
                ledger.append(dict(section="Table 5",arm=f"{model} {task}",metric=name+" (derived)",value=v,source=str(folder),pointer="Per-question accuracy; see reasoning() formula",multiplier=1))

def ablations():
    path="results/qwen--planner-seed2-v3/raw/summary.json"
    data=read(path)
    for key in data["conditions"]:
        for field in ["routed_kept","relative_ppl_increase"]:
            add("Table 6 / Section 7",key,field,path,f"/conditions/{key}/{field}",100)
    for key in data["paired"]:
        for field in ["relative_ppl_gap","ci95/0","ci95/1"]:
            add("Section 7",key,field,path,f"/paired/{key}/{field}",100)
    for target in [40,50]:
        path=f"results/planner--planner-v1/raw/one_shot_hidden/budget-{target}/evaluation.json"
        for field in ["routed_kept","relative_ppl_increase"]:
            add("Table 6",f"hidden only {target}",field,path,"/overall/"+field,100)
    path="results/qwen--imitation-flex-v1/comparison.json"
    for arm,data in read(path)["results"].items():
        for stage in data["conditions"]:
            for key,factor in [("relative_ppl_increase_pct",1),("retention",100)]:
                add("Section 7",arm+" "+stage,key,path,f"/results/{arm}/conditions/{stage}/{key}",factor)
        for key in ["ratio","ratio_ci95/0","ratio_ci95/1"]:
            add("Section 7",arm+" 12M",key,path,f"/results/{arm}/paired/e2e_12m/{key}")
    path="results/qwen--imitation-flex-v1/budget-policy.json"
    for arm in ["Exact","Flexible"]:
        for key,f in [("relative_ppl_increase_pct",1),("retention",100)]:
            add("Section 7",arm,key,path,f"/arms/{arm}/{key}",f)
    for q in ["p05","p95"]:add("Section 7","Flexible",q,path,"/flexible_token_retention/quantiles/"+q,100)
    path="results/neuro--neuro-controls-v1/raw/oracle/evaluation.json"
    for field in ["dense_perplexity","student_perplexity","routed_kept"]:
        add("Section 7","Nearest centroid",field,path,"/overall/"+field,100 if field=="routed_kept" else 1)

def offload():
    prefix="results/mistral--offload-paired-sweep-v1/"
    for arm in ["bf16","q4","fixed","feedback"]:
        for metric in ["tokens_s","ppl","retention","relative_ppl_increase"]+(["speedup_vs_bf16"] if arm!="bf16" else []):
            for sub in ["value","ci95/0","ci95/1"]:
                add("Table 7 / Appendix A",arm,metric+" "+sub,prefix+"primary-progress.json",f"/{arm}/{metric}/{sub}",100 if metric in ["retention","relative_ppl_increase"] else 1)
    path=prefix+"cap-sweep-readback.json"
    for i,cap in enumerate(read(path)["ratio_caps_gib"]):
        for key in [f"paired_nt_over_bf16/{i}",f"paired_95_intervals/{i}/0",f"paired_95_intervals/{i}/1"]:
            add("Appendix A",str(cap)+" GiB",key,path,"/"+key)

def main():
    for path,expected in read("source-sha256.json").items():
        assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==expected,path
    for fn in [setup,curves,baselines,reasoning,ablations,offload]:fn()
    (PAPER/"values.json").write_text(json.dumps(ledger,indent=2)+"\n")
    lines=["# Numerical provenance","","Percent metrics use a multiplier of 100 when the source stores fractions. Interval endpoints retain their original units after conversion. See the script for the recovered-gap and paired-difference formulas.","","| Section | Condition | Quantity | Value | Source and JSON pointer |","|---|---|---|---:|---|"]
    tex=["% Numeric values in the order of paper/provenance.md."]
    for i,r in enumerate(ledger,1):
        src=r["source"]; ptr=r["pointer"]; val=r["value"]
        lines.append(f"| {r['section']} | {r['arm']} | {r['metric']} | {val:.8g} | [{src}](../{src}) <code>{ptr}</code> |")
        tex.append(r"\expandafter\def\csname NTResult"+str(i)+r"\endcsname{"+format(val,'.9g')+"}")
    (PAPER/"provenance.md").write_text("\n".join(lines)+"\n")
    (PAPER/"numbers.tex").write_text("\n".join(tex)+"\n")
    print(f"Verified {len(ledger)} numerical entries and the source manifest.")

if __name__=="__main__":main()
