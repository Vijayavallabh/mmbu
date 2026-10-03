from data_engine.registry.merge_candidates import merge


def _row(name, **kw):
    r = {"name": name, "source_url": kw.pop("url", f"https://x.org/{name}"), "task_types": ["classification"],
         "modality": "MRI", "license": "CC BY 4.0", "access": "open", "evidence_urls": ["https://e"], "_partition": "p"}
    r.update(kw)
    return r


def test_dedupe_union_and_roles():
    rows = [
        _row("HyperKvasir", url="https://datasets.simula.no/hyper-kvasir", n_classes="23", in_public_lists=["gmai-vl-5.5m"]),
        _row("Hyper-Kvasir (labeled)", url="https://datasets.simula.no/hyper-kvasir/", n_classes="23", in_public_lists=["med-mat"]),
        _row("NewSet2026", release_date="2026-08-15", n_classes="5"),
        _row("RadImageNet", n_classes="165"),
        _row("SomeCredentialed", access="credentialed (PhysioNet)"),
    ]
    out = {r["key"]: r for r in merge(rows)}
    hk = out["hyperkvasir"]
    assert set(hk["in_public_lists"].split(";")) == {"gmai-vl-5.5m", "med-mat"}
    assert out["newset2026"]["role"] == "msv_ood"
    assert out["radimagenet"]["status"] == "excluded" and out["radimagenet"]["score"] == 0.0
    assert out["somecredentialed"]["status"] == "excluded_credentialed"
    assert hk["score"] > out["newset2026"]["score"]


def test_denylisted_mirror_flagged():
    out = merge([_row("PBC", hf_id="nirschl-lab/acevedo_et_al_2020", n_classes="8")])
    assert out[0]["hf_id"].startswith("DENYLISTED:")
