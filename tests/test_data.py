import numpy as np
import pandas as pd
import pytest

from fedlearn_health import data


def _toy_uci(tmp_path):
    # Patient 1 has two encounters; encounter 5 is the earlier one (label 1).
    text = (
        "encounter_id,patient_nbr,age,time_in_hospital,payer_code,readmitted\n"
        "10,1,[50-60),3,?,NO\n"
        "5,1,[50-60),2,MC,<30\n"
        "20,2,[70-80),5,?,>30\n"
        "30,3,[60-70),1,BC,<30\n"
    )
    path = tmp_path / "diabetic_data.csv"
    path.write_text(text)
    return path


def test_uci_label_and_first_encounter(tmp_path):
    df = data.load_uci_diabetes(_toy_uci(tmp_path), first_encounter_only=True)
    assert len(df) == 3
    assert "readmitted" not in df.columns
    assert list(df["encounter_id"]) == [5, 20, 30]
    assert list(df[data.LABEL]) == [1, 0, 1]
    assert list(df[data.PATIENT_ID]) == [1, 2, 3]
    # "?" becomes missing
    assert df["payer_code"].isna().tolist() == [False, True, False]


def test_uci_all_encounters(tmp_path):
    df = data.load_uci_diabetes(_toy_uci(tmp_path), first_encounter_only=False)
    assert len(df) == 4
    assert df[data.LABEL].sum() == 2


def _toy_synthea(tmp_path):
    (tmp_path / "patients.csv").write_text(
        "Id,BIRTHDATE,DEATHDATE,GENDER\n"
        "P1,1950-01-01,,F\n"
        "P2,1980-06-15,,M\n"
        "P3,2000-03-01,,F\n"
    )
    (tmp_path / "encounters.csv").write_text(
        "Id,START,STOP,PATIENT,ORGANIZATION,ENCOUNTERCLASS\n"
        "E1,2019-03-01T10:00:00Z,2019-03-01T11:00:00Z,P1,ORG_A,ambulatory\n"
        "E2,2019-05-01T10:00:00Z,2019-05-01T11:00:00Z,P1,ORG_A,wellness\n"
        "E3,2019-07-01T10:00:00Z,2019-07-03T11:00:00Z,P1,ORG_B,inpatient\n"
        "E4,2020-03-01T10:00:00Z,2020-03-04T11:00:00Z,P1,ORG_B,inpatient\n"
        "E5,2019-02-01T10:00:00Z,2019-02-01T11:00:00Z,P2,ORG_B,ambulatory\n"
        "E6,2021-06-01T10:00:00Z,2021-06-05T11:00:00Z,P2,ORG_B,inpatient\n"
        "E7,2020-02-01T10:00:00Z,2020-02-01T11:00:00Z,P3,ORG_A,ambulatory\n"
    )
    return tmp_path


def test_synthea_per_patient_table(tmp_path):
    df = data.load_synthea(_toy_synthea(tmp_path), cutoff="2020-01-01", horizon_days=365)
    # P3 has no encounter before the cutoff and is dropped.
    assert list(df[data.PATIENT_ID]) == ["P1", "P2"]
    # P1: inpatient on 2020-03-01 is inside the horizon. P2: 2021-06-01 is not.
    assert list(df[data.LABEL]) == [1, 0]
    # P1 was seen twice at ORG_A and once at ORG_B before the cutoff.
    assert list(df[data.SITE]) == ["ORG_A", "ORG_B"]
    assert list(df["n_encounters"]) == [3, 1]
    assert list(df["n_inpatient"]) == [1, 0]
    assert df["age"].iloc[0] == pytest.approx(70.0, abs=0.01)


def test_to_arrays_uses_agreed_categories():
    df = pd.DataFrame({
        "age": [50.0, 60.0, 70.0],
        "sex": ["F", "M", "X"],
        data.LABEL: [0, 1, 1],
    })
    X, y, names = data.to_arrays(df, numeric=["age"], categorical={"sex": ["F", "M"]})
    assert names == ["age", "sex=F", "sex=M"]
    assert X.dtype == np.float32
    np.testing.assert_array_equal(X, [[50, 1, 0], [60, 0, 1], [70, 0, 0]])
    np.testing.assert_array_equal(y, [0, 1, 1])


def test_to_arrays_rejects_missing_numeric():
    df = pd.DataFrame({"age": [50.0, np.nan], data.LABEL: [0, 1]})
    with pytest.raises(ValueError):
        data.to_arrays(df, numeric=["age"])
