# Database migrations

A component keeps its data in one SQLite file. Its tables are defined by the `*Entry` models. When a model changes, the files already deployed must change too: this is a **migration**, written as an [Alembic](https://alembic.sqlalchemy.org/) revision.

## Database version

The database version is `MAJOR.MINOR`. It covers all the tables of the file: node, researcher, jobs and GUI.

- Each version is one revision, whose id is the version (`1.1`, `2.0`). The latest revision is the version the software needs.
- The file records its own version.
- Version `1.0` is the first SQLite schema.

## Minor or major

Ask: **can this change run on a hospital's data without asking anyone?**

### Minor: yes

All of these are true:

- no stored information is lost or changes meaning
- it succeeds on every valid existing file
- the node operator has nothing to decide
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
- the node operator has to choose or prepare something

If in doubt, the change is major.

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

The version is checked when a process opens the database, before any table is used.

| Database file | What the component does |
| --- | --- |
| Does not exist | Creates it at the latest version |
| Same version as the software | Opens it |
| Older, only minor versions missing | Upgrades it automatically, then opens it |
| Older, at least one major version missing | Stops without changing it, and shows the command to run |
| Newer than the software | Stops without changing it |
| Has tables but records no version | Stops without changing it |

For a major version, the operator [runs `database upgrade`](../user-guide/deployment/versions.md#component-database). The missing versions, minor and major, are then applied in order. The command shows the first line of each revision's docstring: write it for the operator.

Every upgrade, minor or major:

1. takes the write lock, so that only one process upgrades the file
2. copies the file next to the original, readable by its owner only
3. applies the missing revisions in one transaction
4. checks the foreign keys, then commits
5. writes a `database_migration` event to the [security log](./security-logging.md)

If a step fails, the file keeps its previous content and version, and the component does not start.

There is no downgrade: the operator [restores the copy](../user-guide/deployment/versions.md#going-back-to-the-previous-version).

## Change a table

1. Change the `*Entry` model.
    - Name a new table after what its rows are, plural and in `PascalCase`: `UserRequests`.
    - Name a `CheckConstraint` written as text `ck_<table>_<subject>`; other constraints are named automatically. SQLite changes most tables by rebuilding them, which loses an unnamed `CHECK`.
    - Add a new module containing models to the lists in `migrations/env.py` and `packages/node-api/tests/test_database_schema.py`. Otherwise Alembic ignores its tables, and using them fails with `no such table`.
2. Choose minor or major, and state the reason in the pull request.
3. From the repository root, create the revision with the next version as id. It is written in `fedbiomed/common/migrations/versions/`:

    ```bash
    alembic -x database=/tmp/dev.sqlite upgrade head
    alembic -x database=/tmp/dev.sqlite revision --autogenerate --rev-id 1.1 -m "add dataset owner"
    ```

    The first command creates a development database at the latest version, which the second one compares with the models. Use a new file each time.
4. Complete what Alembic generated. A unit test compares the result with the models. Alembic misses:
    - changes in `CHECK` constraints, which include the values of an enum
    - the name of the `CHECK` of a new `sa.Enum`: add `name="ck_<table>_<column>"`
5. In `packages/fedbiomed/tests/test_db_migrations.py`, test that the upgrade keeps the rows of a file at the previous version.
6. Add the version to [Versions](../user-guide/deployment/versions.md) and to `CHANGELOG.md`. For a major version, describe what the operator has to do.

Rules for revisions:

- **Do not import the models.** They keep changing, and the revision must always do the same thing. Describe the tables in the revision.
- **Do not edit a revision merged into `develop`.** Correct it with a new one. The CI refuses the pull request otherwise.
- **Keep a single history.** If another pull request used the same version first, rebase and take the next one.
- **Do not print or log row values.** They may be sensitive.

## Review a revision

- Is the choice of minor or major right?
- Can the release that will contain it accept this version?
- What happens to the existing rows, including those of the tables that refer to this one?
- Does the test start from a file that contains rows?
