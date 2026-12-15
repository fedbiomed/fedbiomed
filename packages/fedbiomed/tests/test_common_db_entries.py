import fedbiomed.common.db as db_mod
import pytest
from fedbiomed.common.db import get_database
from fedbiomed.common.db_entries import CertificateEntry, SecaggEntry
from fedbiomed.common.exceptions import FedbiomedError
from sqlalchemy import delete, select


@pytest.fixture
def database(tmp_path):
    database = get_database(str(tmp_path / "component.sqlite"))
    database.create_tables([CertificateEntry, SecaggEntry])
    return database


def _certificate(**overrides):
    return {
        "component_id": "node_1",
        "certificate": "-----BEGIN CERTIFICATE-----\n...",
        **overrides,
    }


def _secagg(**overrides):
    return {
        "secagg_id": "secagg_1",
        "secagg_version": "0.1",
        "secagg_elem": 0,
        "parties": ["researcher_1", "node_1", "node_2"],
        "experiment_id": "exp_1",
        "context": {"server_key": 2**2048 + 1, "biprime": 2**1024 + 3},
        **overrides,
    }


def _add(database, entry):
    with database.transaction() as session:
        session.add(entry)


def test_certificate_round_trip(database):
    _add(database, CertificateEntry.from_dict(_certificate()))

    with database.transaction() as session:
        assert session.get(CertificateEntry, "node_1").to_dict() == _certificate()


def test_component_holds_one_certificate(database):
    """A second row for the same component is refused by its primary key."""
    _add(database, CertificateEntry.from_dict(_certificate()))

    with pytest.raises(FedbiomedError, match="FB634.*UNIQUE constraint failed"):
        _add(database, CertificateEntry.from_dict(_certificate(certificate="other")))


def test_certificate_table_writes_no_security_log(database, monkeypatch):
    """Reads, inserts, updates and deletes leave the log to the certificate manager."""
    events = []
    monkeypatch.setattr(
        db_mod.logger, "security_event", lambda **fields: events.append(fields)
    )

    _add(database, CertificateEntry.from_dict(_certificate()))
    with database.transaction() as session:
        session.scalars(select(CertificateEntry)).all()
        session.get(CertificateEntry, "node_1").certificate = "other"
    with database.transaction() as session:
        session.execute(delete(CertificateEntry))

    assert events == []


@pytest.mark.parametrize(
    "data",
    [
        _secagg(),
        _secagg(secagg_elem=1, context={"node_2": "c2VjcmV0"}),
    ],
    ids=["server key", "diffie-hellman"],
)
def test_secagg_round_trip(database, data):
    """Contexts come back as saved, key integers of any size included."""
    _add(database, SecaggEntry.from_dict(data))

    with database.transaction() as session:
        assert session.get(SecaggEntry, "secagg_1").to_dict() == data


def test_secagg_id_holds_one_element(database):
    _add(database, SecaggEntry.from_dict(_secagg()))

    with pytest.raises(FedbiomedError, match="FB634.*UNIQUE constraint failed"):
        _add(database, SecaggEntry.from_dict(_secagg(experiment_id="exp_2")))


def test_secagg_elem_must_be_a_secagg_element_types_value(database):
    with pytest.raises(FedbiomedError, match="FB634.*CHECK constraint failed"):
        _add(database, SecaggEntry.from_dict(_secagg(secagg_elem=2)))


def test_secagg_context_is_not_logged(database, monkeypatch):
    events = []
    monkeypatch.setattr(
        db_mod.logger, "security_event", lambda **fields: events.append(fields)
    )

    _add(database, SecaggEntry.from_dict(_secagg()))

    assert "context=<redacted>" in events[0]["db_args"]
    assert str(2**2048 + 1) not in events[0]["db_args"]
