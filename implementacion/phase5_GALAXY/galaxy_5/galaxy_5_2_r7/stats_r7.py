from fit import cohort
from neurodev_galaxy2.durability import load_json, save_json
from scenes import ARMS, OUT
from stats import interval


def rates(row):
    n=row["n"]
    pairs=row["conflicting_pairs"]
    assert row["correct"]==row["conflict_correct"]+row["agree_correct"]==row["cue_a"]+row["cue_b"]
    assert row["changed_on_conflict"]==row["both_correct"]+row["both_wrong"]
    assert row["conflict_correct"]==pairs+row["both_correct"]-row["both_wrong"]
    return {k:row[k]/den for k,den in (
        ("correct",n),("both_correct",pairs),("changed_on_conflict",pairs),
        ("target_flip",row["interventions"]),("other_stable",row["interventions"]),
        ("cue_a",n//2),("cue_b",n//2),("agree_correct",n//2),("conflict_correct",n//2))}


def summarize():
    result={}
    for name in ("fresh","inherited"):
        rows=[r for g in range(6) for r in load_json(OUT/"test"/f"{name}_{g}.json")["rows"]]
        assert [r["id"] for r in rows]==cohort(name)
        arms={}
        pair={}
        cells=list(rows[0]["oracle"])
        for arm in ARMS:
            samples=[r["arms"][arm] for r in rows]
            table={}
            for key in cells:
                values=[rates(s["cells"][key]) for s in samples]
                table[key]={k:interval([v[k] for v in values]) for k in values[0]}
            pair[arm]=[rates(s["cells"]["joint_2"])["both_correct"] for s in samples]
            ctrl={}
            for k in ("reset","no_cue","cue_swap"):
                vals=[rates(s["controls"][k]) for s in samples]
                ctrl[k]={j:interval([v[j] for v in vals]) for j in ("correct","both_correct")}
            for k in ("target_mass","other_mass","preference_tracks","write_target","write_other","hold_target","hold_other"):
                ctrl[k]=interval([s["controls"][k]/(s["cells"]["joint_2"]["n"] if k.startswith(("write_","hold_")) else 1) for s in samples])
            keep={}
            for k in ("known","joint"):
                v=[s["retention"][k] for s in samples]
                keep[k]={j:interval([r[j]/r["n"] for r in v]) for j in ("before","after")}
                keep[k]["delta"]=interval([(r["after"]-r["before"])/r["n"] for r in v])
            for k in ("A","SET"):
                v=[s["retention"][k] for s in samples]
                keep[k]=dict(identical=all(r["identical"] for r in v),accuracy=interval([r["correct"]/r["n"] for r in v]))
            arms[arm]=dict(cells=table,controls=ctrl,retention=keep)
        joint=arms["learned"]["cells"]["joint_2"]
        behavioral=(joint["both_correct"]["mean"]>=.80 and joint["both_correct"]["ci"][0]>.50 and
                    all(joint[k]["mean"]>=.85 for k in ("correct","target_flip","other_stable")))
        old=arms["learned"]["retention"]
        preservation=all(old[k]["delta"]["ci"][0]>=-.02 for k in ("known","joint")) and all(old[k]["identical"] for k in ("A","SET"))
        contrasts={k:interval([a-b for a,b in zip(pair["learned"],pair[k],strict=True)],alpha=.025) for k in ("fixed","late")}
        oracle={key:interval([rates(r["oracle"][key])["correct"] for r in rows]) for key in cells}
        result[name]=dict(recipients=len(rows),pairs_per_recipient=rows[0]["oracle"]["joint_2"]["conflicting_pairs"],
                          arms=arms,oracle=oracle,contrasts=contrasts,selection=bool(behavioral),
                          preservation=bool(preservation),adoption=bool(behavioral and preservation))
    save_json(OUT/"summary.json",result)
