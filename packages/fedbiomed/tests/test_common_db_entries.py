import fedbiomed.common.db as db_mod
import pytest
from fedbiomed.common.db import get_database
from fedbiomed.common.db_entries import CertificateEntry
from fedbiomed.common.exceptions import FedbiomedError
from sqlalchemy import delete, select


@pytest.fixture
def database(tmp_path):
    database = get_database(str(tmp_path / "component.sqlite"))
    database.create_tables([CertificateEntry])
    return database


def _certificate(**overrides):
    return {
        "component_id": "node_1",
        "certificate": "-----BEGIN CERTIFICATE-----\n...",
        **overrides,
    }


def _add(database, data):
    with database.transaction() as session:
        session.add(CertificateEntry.from_dict(data))


def test_certificate_round_trip(database):
    _add(database, _certificate())

    with database.transaction() as session:
        assert session.get(CertificateEntry, "node_1").to_dict() == _certificate()


def test_component_holds_one_certificate(database):
    """A second row for the same component is refused by its primary key."""
    _add(database, _certificate())

    with pytest.raises(FedbiomedError, match="FB634.*UNIQUE constraint failed"):
        _add(database, _certificate(certificate="other"))


def test_certificate_table_writes_no_security_log(database, monkeypatch):
    """Reads, inserts, updates and deletes leave the log to the certificate manager."""
    events = []
    monkeypatch.setattr(
        db_mod.logger, "security_event", lambda **fields: events.append(fields)
    )

    _add(database, _certificate())
    with database.transaction() as session:
        session.scalars(select(CertificateEntry)).all()
        session.get(CertificateEntry, "node_1").certificate = "other"
    with database.transaction() as session:
        session.execute(delete(CertificateEntry))

    assert events == []
