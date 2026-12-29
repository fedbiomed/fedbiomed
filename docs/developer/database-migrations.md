# Database migrations

A component keeps its data in one SQLite file. Its tables are defined by the `*Entry` models. When a model changes, the files already deployed must change too: this is a **migration**, written as an [Alembic](https://alembic.sqlalchemy.org/) revision.

## Database version

The database version is `MAJOR.MINOR`. It covers all the tables of the file.

- The node and the researcher have their own versions, as they have different tables: those of the node include its jobs and its GUI.
- Each version is one revision, whose id is the version (`1.1`, `2.0`). The latest revision is the version the software needs.
- The file records its own version.
- Version `1.0` is the first SQLite schema.

## Minor or major

**A component applies both automatically, without asking the operator.** The difference is a rule for developers: a major version waits for a [major release](#which-release-can-contain-it), whose release notes announce it.

Ask: **does this change keep everything the hospital stored, on every valid file?**

### Minor: yes

All of these are true:

- no stored information is lost or changes meaning
- it succeeds on every valid existing file
- a process of the previous release that is still running keeps working

Examples:

- add a table or an index
- add a column that is optional or has a default in the database
- allow a new value, for example in `DatasetTypes`
- loosen a constraint

### Major: no

At least one of these is true:

- a table, a column or an allowed value is removed or renamed
- stored values are converted and the original cannot be recovered
- a constraint is tightened, so existing rows may break it: a new `UNIQUE`, an optional column made required
- a process of the previous release that is still running would fail

If in doubt, the change is major.

### Never: a choice for the operator

No one is there to answer. Choose a value that is safe for every file, or make the revision fail with a message that says what to correct.

### No new version

- changes in Python only: methods, `@validates`, security log settings
- a field renamed in the model while its column keeps its name: `last_action: Mapped[str] = mapped_column("action")`
- the content of a JSON column that has its own version: node state, secure aggregation element, channel, job

!!! warning "Class paths stored in the database"
    `Dlbs` rows contain the module and class name of their data loading block. Moving or renaming such a class needs a revision that updates the rows.

## Which release can contain it

| Fed-BioMed release | Minor database version | Major database version |
| --- | --- | --- |
| Major (`7.0.0`) | Yes | Yes |
| Minor (`6.6.0`) | Yes | No |
| Hotfix (`6.6.1`) | No | No |

- A change that needs a major version waits for the next major release. Until then, stop using the column or the table, and keep it in the model.
- A hotfix starts from `master`: its revision would conflict with those already on `develop`.

The CI checks this table on pull requests to `master`.

## What happens on a component

The version is checked each time a process loads the configuration of the component: any command, the node, its GUI, or a researcher notebook.

| Database file | What the component does |
| --- | --- |
| Does not exist | Creates it at the latest version, with the data of the [TinyDB files](../user-guide/deployment/versions.md#database-10) if there are any |
| Same version as the software | Opens it |
| Older | Upgrades it, minor and major versions alike, then opens it |
| Newer than the software | Stops without changing it |
| Has tables but records no version | Stops without changing it |

An upgrade:

1. takes the write lock, so that only one process upgrades the file
2. copies the file next to the original, readable by its owner only
3. applies the missing revisions in one transaction
4. checks the foreign keys, then commits
5. writes a `database_migration` event to the [security log](./security-logging.md), and the path of the copy to the log

If a step fails, the file keeps its previous content and version, and the component does not start.

!!! warning "The revision and its tests are the only protection"
    Nobody confirms an upgrade on a hospital's data. The copy allows going back, but loses what was saved since.
    A process of the previous release that is still running is not detected: it then works on tables it does not know.

There is no downgrade: the operator [restores the copy](../user-guide/deployment/versions.md#going-back-to-the-previous-version).

## Change a table

1. Change the `*Entry` model.
    - Name a new table after what its rows are, plural and in `PascalCase`: `UserRequests`.
    - Name a `CheckConstraint` written as text `ck_<table>_<subject>`; other constraints are named automatically. SQLite changes most tables by rebuilding them, which loses an unnamed `CHECK`.
    - Add a new module containing models to the lists in `fedbiomed/common/migrations/env.py` and `packages/node-api/tests/test_database_schema.py`. Otherwise Alembic ignores its tables, and using them fails with `no such table`.
2. Choose minor or major, and state the reason in the pull request.
3. From the repository root, generate the revision with the next version as id. For the node, it is written in `fedbiomed/node/migrations/versions/`:

    ```bash
    alembic -n node -x database=/tmp/dev.sqlite upgrade head
    alembic -n node -x database=/tmp/dev.sqlite revision --autogenerate --rev-id 1.1 -m "add dataset owner"
    ```

    The first command creates a development database at the latest version, which the second one compares with the models. Use a new file each time.

    For the researcher, use `-n researcher`: it is written in `fedbiomed/researcher/migrations/versions/`. The tables in `fedbiomed/common/db_entries.py` belong to both: create one revision for each.
4. [Check and complete the generated file](#check-a-generated-revision), including its `<reason>`.
5. In `packages/fedbiomed/tests/test_db_migrations.py`, test the upgrade of files that contain rows, in each table the revision changes or that refers to it:
    - from the previous version and from the version of each release
    - with the values most likely to fail: empty, missing, duplicate
6. Add the version to [Versions](../user-guide/deployment/versions.md) and to `CHANGELOG.md`. For a major version, describe what is lost or changes.

Rules for revisions:

- **Do not import the models.** They keep changing, and the revision must always do the same thing. Describe the tables in the revision.
- **Do not edit a revision merged into `develop`.** Correct it with a new one. The CI refuses the pull request otherwise.
- **Keep a single history for each type of component.** If another pull request used the same version first, rebase and take the next one.
- **Do not print or log row values.** They may be sensitive.

## Check a generated revision

A revision is a step from one version of the tables to the next, not a copy of the models. Alembic generates it by comparing the tables built by the previous revisions with the models. It sees **what** differs, not **why**, and ignores the rows: the generated file is a draft.

| You changed | Alembic generates | What to do |
| --- | --- | --- |
| Name of a column | `drop_column` and `add_column`: **its data is lost** | Replace both with `batch_op.alter_column("old", new_column_name="new")` |
| Name of a table | `drop_table` and `create_table`: **its data is lost** | Replace both with `op.rename_table("old", "new")` |
| New required column | `add_column` with `nullable=False`: fails if the table has rows | Add a `server_default`, or fill the column before making it required |
| Meaning or format of stored values | Nothing | Convert the rows with `op.execute` |
| `CHECK` constraint, including the values of an enum | Nothing | Replace the constraint |
| New `sa.Enum` column | A `CHECK` without name | Add `name="ck_<table>_<column>"` |

A unit test compares the resulting tables with the models, but not the rows: a revision that loses data passes it.

## Review a revision

- Is the choice of minor or major right?
- Can the release that will contain it accept this version?
- What happens to the existing rows, including those of the tables that refer to this one?
- Does the test start from a file that contains rows?
