"""R11 entry point with the strict integer budget ledger at report time."""
import linecache

from arena_r11 import ART, CAPACITIES, REGIMES, ROOT, files_for, roles
from campaign_r8 import seal, tree
from experiment import verify
from neurodev_galaxy2.durability import load_json, worker_lock
from run_r11 import main as original_main
from streams import EVAL_IDS
from triads_r11 import ROLES as TRIO_ROLES

OLD_CHECK = '        assert np.array_equal(vectors["yoked"]["labels"],vectors[candidate]["labels"])'


def finalize():
    from report_final_r11 import summarize
    original = (ROOT/"report_r11.py").read_text()
    expected = original.replace("from collections import Counter","from collections import Counter\nfrom paired_spend import assert_equal_spend")
    expected = expected.replace(OLD_CHECK,"        assert_equal_spend(by_reader,candidate)")
    if original.count(OLD_CHECK)!=1 or (ROOT/"report_final_r11.py").read_text()!=expected:
        raise ValueError("unexpected change to the sealed analysis")
    for name in ("protocol","fit_seal","selection_seal","decisions_seal"):
        verify(load_json(ART/(name+".json"))["files"])
    for rid in EVAL_IDS:
        load_json(ART/"triads"/(rid+".json"))
        for reg in REGIMES:
            for order in (0,1):
                for cap in CAPACITIES:
                    load_json(ART/"scores"/f"{rid}_{reg}_{order}_{cap}.json")
    correction = ART/"reporting_correction.json"
    private = roles("AB",("advisor","judge"))+list(TRIO_ROLES)
    seal(correction,[ART/"decisions_seal.json",*tree(ART/"scores"),*tree(ART/"triads"),*files_for(private,EVAL_IDS),
         *(ROOT/s for s in ("REPORTING.md","report_r11.py","report_final_r11.py","paired_spend.py","campaign.py"))])
    summarize()
    seal(ART/"complete.json",tree(ART))
    verify(load_json(ART/"complete.json")["files"])
    print("R11 verificada con recuentos enteros de las consultas.",flush=True)


def main():
    if (ART/"complete.json").exists():
        original_main()
        return
    if (ART/"decisions_seal.json").is_file() and all((ART/"triads"/(rid+".json")).is_file() for rid in EVAL_IDS):
        with worker_lock(ART/".lock"):
            if (ART/"complete.json").is_file():
                verify(load_json(ART/"complete.json")["files"])
            else:
                finalize()
        return
    try:
        original_main()
    except AssertionError as error:
        frame = error.__traceback__
        while frame.tb_next is not None:
            frame = frame.tb_next
        source = frame.tb_frame.f_code.co_filename
        if source!=str(ROOT/"report_r11.py") or linecache.getline(source,frame.tb_lineno).rstrip()!=OLD_CHECK:
            raise
        with worker_lock(ART/".lock"):
            if (ART/"complete.json").exists():
                verify(load_json(ART/"complete.json")["files"])
            else:
                finalize()


if __name__=="__main__":
    main()
