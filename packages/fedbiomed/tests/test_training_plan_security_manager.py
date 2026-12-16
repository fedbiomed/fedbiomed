import re

import fedbiomed.node.training_plan_security_manager as tpsm_module
import pytest
from fedbiomed.common.constants import TrainingPlanApprovalStatus, TrainingPlanStatus
from fedbiomed.common.exceptions import (
    FedbiomedError,
    FedbiomedTrainingPlanSecurityManagerError,
)
from fedbiomed.common.message import ApprovalRequest, TrainingPlanStatusRequest
from fedbiomed.node.training_plan_security_manager import TrainingPlanSecurityManager

APPROVED = TrainingPlanApprovalStatus.APPROVED
PENDING = TrainingPlanApprovalStatus.PENDING
REJECTED = TrainingPlanApprovalStatus.REJECTED
SOURCE = "class PlanA:\n    pass\n"
OTHER_SOURCE = "class PlanB:\n    pass\n"
ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z")


@pytest.fixture
def manager(tmp_path):
    return TrainingPlanSecurityManager(
        db=str(tmp_path / "node.json"),
        node_id="node_1",
        node_name="node",
        tp_approval=True,
    )


@pytest.fixture
def plan_file(tmp_path):
    """Writes a training plan file and returns its path."""

    def write(source=SOURCE, name="plan.txt"):
        path = tmp_path / name
        path.write_text(source)
        return str(path)

    return write


@pytest.fixture
def logger(mocker):
    return mocker.patch("fedbiomed.node.training_plan_security_manager.logger")


def _register(manager, plan_file, name="plan_a", source=SOURCE, **kwargs):
    return manager.register_training_plan(
        name=name,
        description="desc",
        path=plan_file(source, f"{name}.txt"),
        **kwargs,
    )


def _approval_request(source=SOURCE):
    return ApprovalRequest(
        researcher_id="researcher_1",
        request_id="request_1",
        training_plan=source,
        description="requested plan",
    )


def _status_request(source=SOURCE):
    return TrainingPlanStatusRequest(
        researcher_id="researcher_1",
        request_id="request_1",
        experiment_id="exp_1",
        training_plan=source,
    )


def test_file_and_its_source_have_the_same_hash(manager, plan_file):
    digest, algorithm, source = manager._create_hash(plan_file())

    assert (algorithm, source, len(digest)) == ("SHA256", SOURCE, 64)
    assert manager._create_hash(SOURCE, from_string=True) == (digest, "SHA256", SOURCE)


def test_hash_ignores_comments_and_blank_lines(manager):
    commented = "# A comment\nclass PlanA:\n\n    pass  # nothing\n"

    assert (
        manager._create_hash(commented, from_string=True)[0]
        == manager._create_hash(SOURCE, from_string=True)[0]
    )


@pytest.mark.parametrize("error", [PermissionError, OSError])
def test_unreadable_file_cannot_be_hashed(manager, plan_file, monkeypatch, error):
    path = plan_file()

    def refuse(*_args, **_kwargs):
        raise error("refused")

    # Shadows the built-in `open` in the manager's module only
    monkeypatch.setattr(tpsm_module, "open", refuse, raising=False)
    with pytest.raises(FedbiomedTrainingPlanSecurityManagerError, match="FB606"):
        manager._create_hash(path)


def test_missing_file_cannot_be_hashed(manager, tmp_path):
    with pytest.raises(FedbiomedTrainingPlanSecurityManagerError, match="not found"):
        manager._create_hash(str(tmp_path / "missing.txt"))


def test_invalid_code_cannot_be_hashed(manager):
    with pytest.raises(FedbiomedTrainingPlanSecurityManagerError, match="minify"):
        manager._create_hash("class PlanA", from_string=True)


@pytest.mark.parametrize("source", [None, 18, {"a": 1}, ["a"]])
def test_only_text_can_be_hashed(manager, source):
    with pytest.raises(FedbiomedTrainingPlanSecurityManagerError, match="FB606"):
        manager._create_hash(source)


def test_registered_plan_is_approved_with_its_file_content(manager, plan_file):
    training_plan_id = _register(manager, plan_file)

    plan = manager.get_training_plan_by_id(training_plan_id, secure=False)
    assert training_plan_id.startswith("training_plan_")
    assert {
        k: plan[k]
        for k in ("name", "training_plan", "training_plan_type", "training_plan_status")
    } == {
        "name": "plan_a",
        "training_plan": SOURCE,
        "training_plan_type": "registered",
        "training_plan_status": "Approved",
    }
    dates = ("date_registered", "date_last_action")
    assert all(ISO_DATE.fullmatch(plan[date]) for date in dates)


def test_register_keeps_a_given_id(manager, plan_file):
    assert _register(manager, plan_file, training_plan_id="tp_1") == "tp_1"


def test_register_refuses_an_unknown_type(manager, plan_file):
    with pytest.raises(FedbiomedTrainingPlanSecurityManagerError, match="Unknown"):
        _register(manager, plan_file, training_plan_type="default")


@pytest.mark.parametrize(
    "name, source, column",
    [("plan_a", OTHER_SOURCE, "name"), ("plan_b", SOURCE, "hash")],
    ids=["name", "code"],
)
def test_register_refuses_a_name_or_code_already_used(
    manager, plan_file, name, source, column
):
    _register(manager, plan_file)

    with pytest.raises(FedbiomedError, match=f"FB634.*TrainingPlans.{column}"):
        _register(manager, plan_file, name=name, source=source)


@pytest.mark.parametrize(
    "state, matches",
    [
        (None, True),
        (APPROVED, True),
        (REJECTED, False),
        (TrainingPlanStatus.REGISTERED, True),
        (TrainingPlanStatus.REQUESTED, False),
    ],
)
def test_check_status_matches_code_and_state(manager, plan_file, state, matches):
    _register(manager, plan_file)

    found, plan = manager.check_training_plan_status(SOURCE, state)

    assert found is matches
    assert (plan["name"] if matches else plan) == ("plan_a" if matches else None)


def test_check_status_of_unknown_code(manager):
    assert manager.check_training_plan_status(SOURCE, None) == (False, None)


def test_check_status_refuses_other_states(manager):
    with pytest.raises(FedbiomedTrainingPlanSecurityManagerError, match="FB606"):
        manager.check_training_plan_status(SOURCE, "Approved")


def test_plan_is_found_by_name_code_or_id(manager, plan_file):
    training_plan_id = _register(manager, plan_file)

    assert manager.get_training_plan_by_name("plan_a")["training_plan_id"] == (
        training_plan_id
    )
    assert manager.get_training_plan_from_database(SOURCE)["training_plan_id"] == (
        training_plan_id
    )
    assert manager.get_training_plan_by_id(training_plan_id)["name"] == "plan_a"


def test_unknown_plan_is_not_found(manager):
    assert manager.get_training_plan_by_name("plan_a") is None
    assert manager.get_training_plan_from_database(SOURCE) is None
    assert manager.get_training_plan_by_id("tp_1") is None


@pytest.mark.parametrize("secure, shown", [(True, False), (False, True)])
def test_get_by_id_hides_the_hash_when_secure(manager, plan_file, secure, shown):
    plan = manager.get_training_plan_by_id(_register(manager, plan_file), secure)

    assert ("hash" in plan) is shown


def test_requested_plan_is_saved_pending(manager):
    reply = manager.reply_training_plan_approval_request(_approval_request())

    training_plan_id = reply.get_param("training_plan_id")
    plan = manager.get_training_plan_by_id(training_plan_id)
    assert reply.get_param("success") is True
    assert {
        k: plan[k]
        for k in (
            "name",
            "description",
            "researcher_id",
            "training_plan",
            "training_plan_type",
            "training_plan_status",
        )
    } == {
        "name": training_plan_id,
        "description": "requested plan",
        "researcher_id": "researcher_1",
        "training_plan": SOURCE,
        "training_plan_type": "requested",
        "training_plan_status": "Pending",
    }
    assert "date_last_action" not in plan


def _request_and_review(manager, action):
    """Requests the `SOURCE` plan, then approves or rejects it unless `action` is None."""
    training_plan_id = manager.reply_training_plan_approval_request(
        _approval_request()
    ).get_param("training_plan_id")
    if action is not None:
        getattr(manager, action)(training_plan_id)
    return training_plan_id


@pytest.mark.parametrize(
    "action, message",
    [
        (None, "already sent for Approval"),
        ("approve_training_plan", "already Approved"),
        ("reject_training_plan", "rejected by the node"),
    ],
    ids=["pending", "approved", "rejected"],
)
def test_requesting_a_saved_plan_again_reports_its_status(manager, action, message):
    training_plan_id = _request_and_review(manager, action)

    reply = manager.reply_training_plan_approval_request(_approval_request())

    assert reply.get_param("success") is True
    assert reply.get_param("training_plan_id") == training_plan_id
    assert message in reply.get_param("message")
    assert len(manager.list_training_plans(verbose=False)) == 1


def test_requesting_invalid_code_fails(manager, logger):
    reply = manager.reply_training_plan_approval_request(_approval_request("class A"))

    assert reply.get_param("success") is False
    assert reply.get_param("training_plan_id") is None
    assert "Can not check" in reply.get_param("message")
    assert manager.list_training_plans(verbose=False) == []


def test_requesting_a_plan_fails_when_it_cannot_be_saved(manager, logger, mocker):
    mocker.patch.object(
        manager._database, "transaction", side_effect=FedbiomedError("FB634")
    )

    reply = manager.reply_training_plan_approval_request(_approval_request())

    assert reply.get_param("success") is False
    assert reply.get_param("training_plan_id") is None
    assert "Cannot add" in reply.get_param("message")


@pytest.mark.parametrize(
    "action, status, message",
    [
        ("approve_training_plan", "Approved", "training can start"),
        (None, "Pending", "waiting for a review"),
        ("reject_training_plan", "Rejected", "training is not possible"),
    ],
    ids=["approved", "pending", "rejected"],
)
def test_status_reply_gives_the_saved_status(manager, action, status, message):
    training_plan_id = _request_and_review(manager, action)

    reply = manager.reply_training_plan_status_request(_status_request())

    assert reply.get_param("status") == status
    assert reply.get_param("training_plan_id") == training_plan_id
    assert message in reply.get_param("msg")
    assert reply.get_param("approval_obligation") is True


def test_status_reply_of_an_unknown_plan(manager):
    reply = manager.reply_training_plan_status_request(_status_request())

    assert reply.get_param("status") == "Not Registered"
    assert reply.get_param("training_plan_id") is None
    assert "Unknown training plan" in reply.get_param("msg")


def test_status_reply_when_approval_is_not_required(tmp_path):
    manager = TrainingPlanSecurityManager(
        db=str(tmp_path / "node.json"), node_id="node_1", node_name="node"
    )

    reply = manager.reply_training_plan_status_request(_status_request())

    assert reply.get_param("approval_obligation") is False


def test_status_reply_reports_an_error(manager, logger):
    reply = manager.reply_training_plan_status_request(_status_request("class A"))

    assert (reply.get_param("success"), reply.get_param("status")) == (False, "Error")


def test_update_replaces_the_code_and_keeps_the_status(manager, plan_file):
    training_plan_id = _register(manager, plan_file)

    manager.update_training_plan_hash(training_plan_id, plan_file(OTHER_SOURCE))

    plan = manager.get_training_plan_by_id(training_plan_id, secure=False)
    assert plan["training_plan"] == OTHER_SOURCE
    assert plan["hash"] == manager._create_hash(OTHER_SOURCE, from_string=True)[0]
    assert plan["training_plan_status"] == "Approved"


def test_update_accepts_the_plan_own_code(manager, plan_file):
    """The CLI lets the administrator give the same file again."""
    training_plan_id = _register(manager, plan_file)

    manager.update_training_plan_hash(training_plan_id, plan_file())

    assert manager.get_training_plan_by_id(training_plan_id)["training_plan"] == SOURCE


def test_update_refuses_the_code_of_another_plan(manager, plan_file):
    training_plan_id = _register(manager, plan_file)
    _register(manager, plan_file, name="plan_b", source=OTHER_SOURCE)

    with pytest.raises(FedbiomedError, match="FB634.*TrainingPlans.hash"):
        manager.update_training_plan_hash(training_plan_id, plan_file(OTHER_SOURCE))


def test_update_refuses_an_unknown_plan(manager, plan_file):
    with pytest.raises(FedbiomedTrainingPlanSecurityManagerError, match="not found"):
        manager.update_training_plan_hash("tp_1", plan_file())


@pytest.mark.parametrize(
    "action, status",
    [("approve_training_plan", "Approved"), ("reject_training_plan", "Rejected")],
)
def test_approve_and_reject_set_status_and_notes(manager, logger, action, status):
    training_plan_id = _request_and_review(manager, None)

    getattr(manager, action)(training_plan_id, "reviewed")

    plan = manager.get_training_plan_by_id(training_plan_id)
    assert (plan["training_plan_status"], plan["notes"]) == (status, "reviewed")
    assert ISO_DATE.fullmatch(plan["date_last_action"])


def test_setting_the_same_status_changes_nothing(manager, plan_file, logger):
    training_plan_id = _register(manager, plan_file)
    before = manager.get_training_plan_by_id(training_plan_id)

    manager.approve_training_plan(training_plan_id, "again")

    assert manager.get_training_plan_by_id(training_plan_id) == before
    logger.warning.assert_called_once()


def test_status_of_an_unknown_plan_cannot_be_set(manager):
    with pytest.raises(FedbiomedTrainingPlanSecurityManagerError, match="FB606"):
        manager.approve_training_plan("tp_1")


def test_deleted_plan_is_gone(manager, plan_file):
    training_plan_id = _register(manager, plan_file)

    manager.delete_training_plan(training_plan_id)

    assert manager.get_training_plan_by_id(training_plan_id) is None


def test_unknown_plan_cannot_be_deleted(manager):
    with pytest.raises(FedbiomedTrainingPlanSecurityManagerError, match="FB606"):
        manager.delete_training_plan("tp_1")


def test_list_gives_plans_without_the_hash(manager, plan_file):
    _register(manager, plan_file)

    (plan,) = manager.list_training_plans(verbose=False)

    assert plan["training_plan"] == SOURCE
    assert "hash" not in plan


@pytest.mark.parametrize(
    "select_status, names",
    [
        (APPROVED, ["plan_a"]),
        ([PENDING], ["requested"]),
        ([APPROVED, PENDING], ["plan_a", "requested"]),
    ],
)
def test_list_filters_by_status(manager, plan_file, select_status, names):
    _register(manager, plan_file)
    training_plan_id = manager.reply_training_plan_approval_request(
        _approval_request(OTHER_SOURCE)
    ).get_param("training_plan_id")

    plans = manager.list_training_plans(select_status=select_status, verbose=False)

    assert [p["name"] for p in plans] == [
        training_plan_id if name == "requested" else name for name in names
    ]


@pytest.mark.parametrize(
    "search, names",
    [
        ({"by": "name", "text": "PLAN_"}, ["plan_a", "plan_b"]),
        ({"by": "name", "text": "lan"}, []),
        # `%` and `_` are plain characters, not wildcards
        ({"by": "name", "text": "plan%"}, []),
        ({"by": "name", "text": "pla_"}, []),
        ({"by": "unknown", "text": "plan"}, []),
    ],
    ids=["prefix ignoring case", "not a prefix", "percent", "underscore", "unknown"],
)
def test_list_searches_a_field_by_prefix(manager, plan_file, search, names):
    _register(manager, plan_file)
    _register(manager, plan_file, name="plan_b", source=OTHER_SOURCE)

    plans = manager.list_training_plans(search=search, verbose=False)

    assert [p["name"] for p in plans] == names


def test_list_sorts_by_a_field(manager, plan_file):
    _register(manager, plan_file, name="plan_b")
    _register(manager, plan_file, name="plan_a", source=OTHER_SOURCE)

    plans = manager.list_training_plans(sort_by="name", verbose=False)

    assert [p["name"] for p in plans] == ["plan_a", "plan_b"]


def test_list_sorts_unset_values_last(manager, plan_file):
    requested_id = _request_and_review(manager, None)
    _register(manager, plan_file, source=OTHER_SOURCE)

    plans = manager.list_training_plans(sort_by="date_last_action", verbose=False)

    assert [p["name"] for p in plans] == ["plan_a", requested_id]


@pytest.mark.parametrize("sort_by", ["hash", "unknown"])
def test_list_does_not_sort_by_hidden_or_unknown_fields(
    manager, plan_file, logger, sort_by
):
    _register(manager, plan_file, name="plan_b")
    _register(manager, plan_file, name="plan_a", source=OTHER_SOURCE)

    plans = manager.list_training_plans(sort_by=sort_by, verbose=False)

    assert [p["name"] for p in plans] == ["plan_b", "plan_a"]
    logger.warning.assert_called_once()


def test_verbose_list_prints_plans_without_their_code(manager, plan_file, capsys):
    _register(manager, plan_file)

    (plan,) = manager.list_training_plans(verbose=True)

    printed = capsys.readouterr().out
    assert "plan_a" in printed and "PlanA" not in printed
    assert plan["training_plan"] == SOURCE
