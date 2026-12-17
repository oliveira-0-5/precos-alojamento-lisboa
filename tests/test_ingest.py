from pathlib import Path

import pandas as pd

from lisbon_pricing.ingest import KEEP_COLUMNS, anonymise_hosts, read_snapshot


def test_same_host_keeps_one_group_without_exposing_the_id() -> None:
    hosts = pd.Series([9001, 9002, 9001, 9003])

    groups = anonymise_hosts(hosts)

    assert groups[0] == groups[2]
    assert groups.nunique() == 3
    assert not set(groups) & set(hosts)


def test_personal_columns_never_leave_ingestion(tmp_path: Path) -> None:
    raw = {column: ["2026-09-20"] for column in KEEP_COLUMNS}
    raw |= {"host_id": [9001], "host_name": ["Maria"], "host_url": ["u"], "a_new_column": ["x"]}
    raw |= {"name": ["Maria's flat"], "description": ["d"], "license": ["123/AL"]}
    pd.DataFrame(raw).to_csv(tmp_path / "listings.csv.gz", index=False)

    df = read_snapshot(tmp_path)

    assert set(df.columns) == {*KEEP_COLUMNS, "host_group"}
