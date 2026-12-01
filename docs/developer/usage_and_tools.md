# Developer usages and tools

## Introduction

The purpose of this guide is to explicit the coding
rules and conventions used for this project and explain the
use of some of our tools.

This guide is dedicated to all Fed-BioMed developers: Contributors, Reviewers, Team Developers, Core Developers.

Some aspects of this guide may change in the future, stay alert for such changes.


## Code

### Coding environment

Except for some **bash** tools and scripts, the **python** language is used for most parts of the code.

**conda** is used to ease the installation of python and the necessary packages.

### Coding style

We try to stick as close as possible to python coding style as described [here](https://docs.python-guide.org/writing/style/)

We do not enforce coding style validation at each commit. In the future, we may implement some of the tools described [here](https://towardsdatascience.com/4-pre-commit-plugins-to-automate-code-reviewing-and-formatting-in-python-c80c6d2e9f5)

### Coding rules

Project specific [coding rules](https://github.com/fedbiomed/fedbiomed/blob/master/CODING_RULES.md) come in addition to general coding style. Their goal is to favour code homogeneity within the project. They are meant to evolve during the project when needed.
They also include advice for managing branches (commits, pushes, merges vs rebase).

### License

Project code files should begin with these comment lines to help trace their origin:
```
# This file is originally part of Fed-BioMed
# SPDX-License-Identifier: Apache-2.0
```

Code files can be reused from another project with a compatible non-contaminating license.
They shall retain the original license and copyright mentions.
The `CREDIT.md` file and `credit/` directory shall be completed and updated accordingly.

### Authors

Project does not mention authors in the code files. Developers can add themselves to `AUTHORS.md` and `pyproject.toml`.


## Repositories

### Framework

The framework is contained in [one git repository](https://github.com/fedbiomed/fedbiomed) with 2 functional parts:

* node: the library and tools to run on each node

* researcher: the library and tools to run on researcher's side

### Documentation

The documentation source files are located under the `docs` directory in the Fed-BioMed repository.

The documentation is built using MkDocs, with Mike managing documentation versions and aliases. The generated static files are published to the `fedbiomed/fedbiomed-docs-public` repository and served at [docs.fedbiomed.org](https://docs.fedbiomed.org/).

#### Events for documentation build

Documentation deployment is triggered in two ways:

- **Automatic release deployment:** The `deploy.yml` workflow calls `build-and-deploy-documentation.yml` after all three Python packages have been successfully published to PyPI and the GitHub release has been created.
- **Manual deployment:** The `build-and-deploy-documentation.yml` workflow can be started manually by specifying an existing release version and, optionally, a documentation alias.

Automatic release deployments update the `latest` documentation alias.

#### Process flow for documentation deployment

1. Check out the Fed-BioMed repository at the release commit.
2. Check out the `fedbiomed/fedbiomed-docs-public` repository.
3. Restore the previously deployed documentation versions.
4. Install the documentation dependencies using PDM.
5. Build the documentation and update the version and alias using Mike.
6. Export the generated static files to the public documentation repository.
7. Commit and push the changes.

For manual deployments, the workflow checks out the Git tag corresponding to the requested version.

#### Manual build for testing

Using the [development environment](./development-environment.md), run the following commands from the repository root:

```shell
pdm sync -G docs
pdm run mkdocs serve
```

The documentation is available locally at `http://localhost:8000`.

To build the documentation without starting the development server:

```shell
pdm run mkdocs build
```

These commands allow developers to verify changes to documentation files and Python docstrings before submitting a pull request.

For more information about the release workflow, see [Continuous Integration](./ci.md#package-compatibility-and-releases).

## Roles and accesses

Current roles in Fed-BioMed development process are:

- **Fed-BioMed Users**: people using Fed-BioMed for research and/or deployment in collaborative learning applications, and reporting issues.
- **Fed-BioMed Contributors**: developers proposing their changes to the Fed-BioMed code and documentation via pull requests.
- **Fed-BioMed Reviewers**: developers reviewing the pull requests.
    * Reviewers can be Contributors, Team Developers or Core Developers.
- **Fed-BioMed Team Developers**: developers recurrently proposing changes to the Fed-BioMed code and documentation via pull requests, and working in coordinated manner with other Team Developers
    * Currently, Team Developers are chosen by the existing Team Developers among the volunteer Contributors.
- **Fed-BioMed Core Developers**: developers coordinating the coding of components and documentation of Fed-BioMed, design of extensions and modifications the API.
    * Currently, Core Developers also give final approval and merge the pull requests
    * and new Core Developers are chosen by the existing Core Developers among the Team Developers.

In terms of mapping to accounts and roles on GitHub Fed-BioMed repository and organization:

- Users and Contributors have no specific access to the Fed-BioMed repository, they are not member of the Fed-BioMed GitHub organization
-  Reviewers and Team Developers receive the [github repository *write* access](https://docs.github.com/en/organizations/managing-user-access-to-your-organizations-repositories/repository-roles-for-an-organization).
- Core Developers receive the [github repository *maintain* access](https://docs.github.com/en/organizations/managing-user-access-to-your-organizations-repositories/repository-roles-for-an-organization).

**Fed-BioMed developers/users access are personal and shall not be shared with someone else.**

Reviewers, Team Developers and Core Developers receive:

- registration as *members* of the [GitHub Fed-BioMed organization](https://github.com/fedbiomed), and membership in the *Developers* team (plus *CoreDevelopers* team for Core Cevelopers) of the organization
- invitation to Fed-BioMed developer Discord server
- registration in Fed-BioMed developer mailing lists (
    discussion list `fedbiomed-developers _at_ inria _dot_ fr`,
    development notifications list `fedbiomed-notifications _at_ inria _dot_ fr`)
- invitation to Fed-BioMed technical team shared files zone on `mybox.inria.fr`

Current list of Core Developers listed by alphabetical order:

- Sergen Cansiz
- Lucie Chambon
- Francesco Cremonesi
- Ali Tolga Dinçer
- Marco Lorenzi
- Jhonatan Torres
- Marc Vesin


## Lifecycle

### Gitflow paradigm

The gitflow paradigm must be followed when creating new development branches and for code release ( see [here](https://datasift.github.io/gitflow/IntroducingGitFlow.html) or [here](https://www.atlassian.com/fr/git/tutorials/comparing-workflows/gitflow-workflow))

### Release, next release

Creating a release or integrating a feature to the next release is the responsibility of Core Developers.

As we use the **gitflow** paradigm, the `master` branch of each repository contains the releases.
Next release is integrated under `develop`.

In other words, the `master` and `develop` branches are protected and only writable by Core Developers.

#### Preparing a unified release

Fed-BioMed uses a unified versioning strategy for the core, Node API and GUI packages.

Before creating a release, update the package versions and internal dependency pins in the following files:

| File | Values to update |
| --- | --- |
| `packages/fedbiomed/src/fedbiomed/__init__.py` | Core `__version__` |
| `packages/fedbiomed/pyproject.toml` | Node API and GUI optional dependency pins |
| `packages/node-api/pyproject.toml` | API version and core dependency pin |
| `packages/node-ui/pyproject.toml` | GUI version and API dependency pin |

All package versions and internal dependency pins must match the intended release version.

Update dependency lock files where applicable and verify that the release candidate passes the required tests.

Once the release commit is available on the release branch according to the Gitflow process, create a single version tag:

```shell
git tag vX.Y.Z
git push origin vX.Y.Z
```

Replace `X.Y.Z` with the actual release version.

This tag triggers the package release workflow and Docker publication workflow. No separate package-specific tags are required.

The package release workflow validates versions, builds and tests the distributions, publishes the packages to PyPI, creates the GitHub release and deploys the documentation.

See [Continuous Integration](./ci.md#package-compatibility-and-releases) for the release workflow and recovery procedure.

### Pull request

New features are developed in a `feature` branch (refer to gitflow paradigm).

Branch name for developing new features should start with `feature/` and make them easily linkable with the corresponding issue. For example if the branch is related to issue 123, name it `feature/123-my-short-explanation`.

When the feature is ready, the Developer creates a **pull request** (PR) via GitHub. Be sure to request merging to the `develop` branch.

The Core Developers team then assigns the pull request one Core Developer (*Assignee* PR field in GitHub) and one Reviewer (*Reviewer* PR field in GitHub). The *Assignee* and the *Reviewer* can be the same physical person, but they both shall be different people from the developer of the feature.

The *Reviewer* then does a technical review of the pull request evaluating:

- the functional correctness of the feature (eg match with implemented algorithm or formula)
- the maturity of the feature implementation including conformance to the [**definition of done** (DoD)](./definition-of-done.md).
- the absence of technical regression introduced by the feature
- the technical coherence of the implementation of the feature with the existing code base

The *Reviewer* marks the PR as *Approved* in GitHub once it is technically ready to be merged.

The *Assignee* assesses:

- the interest of the feature in relation with the project goal and roadmap
- the absence of functional conflict introduced by the feature
- the valid timeline for merging the feature (if any dependency with other features)

The *Assignee* merges the PR if it meets these requirements and it is *Approved*. If the merging needs to be delayed for some reason, the *Assignee* gives the final approval for merging with its condition/timeline as a comment of the PR.

Once a branch is merged (or stalled , abandoned) it is usually deleted.
If there is some reason to keep it, it should then be renamed to something starting with `attic/` (eg `attic/short-description-of-branch`).


## Organization and Scrum

* **The development team** is in charge of implementing Fed-BioMed's product goal, using product backlog and roadmap. It carries the bulk of the development effort, coordinating the work of Reviewers, Team Developers, Core Developers.

    It works as an agile team inspiring from [Scrum](https://scrumguides.org/docs/scrumguide/v2020/2020-Scrum-Guide-US.pdf) and loosely implementing it. Development team's work is usually organized in sprints.

    Reviewers, Team Developers and Core Developers are welcome to the team meetings (daily meeting, sprint review, sprint retrospective) in the developer Discord lounge.

    Core Developers are invited to sprint planning meetings.
    Reviewers and Team Developers can be invited to sprint planning meetings depending on their involvement in current actions.

    Participating to the meetings is recommended in periods when one is actively taking part in a major development action where interaction is needed with other team members.

* **External developers** are autonomous developers (Contributors) working at their own pace. This typically fits primarily for punctual contribution, work on some specific function, PoC, etc. External developers are encouraged to interact with the development team to ensure coherence of their planned contributions with the rest of the development activity.


### Product goal


Fed-BioMed is an open-source software platform for collaborative health data programs. It enables hospitals, biobanks, registries, clinical networks, and any organization holding sensitive health or subject data to collaborate with research teams and industry partners in a privacy-preserving way - without sharing or moving that data.

Fed-BioMed is an ecosystem of partners with diverse objectives - researchers, industry, consortia - united by a shared commitment to collaborative studies in the healthcare domain.

Fed-BioMed offers a modular set of core capabilities that can work together or be adopted selectively to fit the specific needs of each organization:

* Federated framework: Provides the foundation to deploy, connect, and manage distributed data nodes across institutions, supporting long-term, multi-study collaboration within a federation of partners, by joining an existing federation or creating a new one.
* Federated access control: Enforces fine-grained, role-based, decentralized permissions over who can access data and trigger computations across the federation, translating governance rules and regulatory requirements into consistent, auditable controls
* Federated discovery: Enables exploration and querying of distributed datasets for cohort definition and feasibility studies through shared metadata, relying on common data models and standards. 
* Federated preparation: Provides coordinated methods for preprocessing, harmonization, augmentation and presentation of distributed datasets consistently across sites
* Federated analytics: Performs distributed statistical analysis and exploratory computations to extract global insights across datasets without pooling data
* Federated learning: Trains and evaluates machine learning models across distributed datasets producing globally informed models while data stays local
* Federated integration: Interoperates with existing software pipelines at each site by leveraging common data models, standardized data exchange formats and shared metadata schemas

Fed-BioMed is built on key transversal principles:

* Security by design: Raw data never leaves its original location. Access is minimized, local and secured at every layer.
* Governance: Data owners retain full control, defining study-specific permissions that contribute to compliance with legal and regulatory requirements.
* Accessible user experience: The platform provides interfaces for users with diverse backgrounds, from clinicians to data scientists.
* Easy deployment: Organizations can set up their federated node quickly, and operate it with minimal effort


### Product backlog

Product backlog is a [Scrum artifact](https://scrumguides.org/docs/scrumguide/v2020/2020-Scrum-Guide-US.pdf)
composed of the product goal and product backlog entries. Each product backlog entry can contain a functional requirement, a user story, a task, etc.

Product backlog entries are:

* all milestones except those with a *[PoC]* mark starting their title
* issues with a *product backlog* label

Product backlog is modified **by the product owner or with explicit validation of the product owner**.

Modifications of the product backlog include:

- adding new entries (issues/milestones) to the *product backlog*
- during sprint planning, moving issues from the *product backlog* to the new sprint's backlog (they are selected for next sprint) by placing them in the [Fed-BioMed Dev board](https://github.com/orgs/fedbiomed/projects/2)
- during sprint planning, moving back incomplete issues from the previous sprint's backlog to the *product backlog* (they won't be continued during next sprint)
- moving *product backlog* issues to *attic* (they are now considered obsolete)
- closing product backlog milestones

Note: product backlog entries and sprint backlog entries can mention "priority 1", etc. in their description to explicitly link to a product goal priority.


### Sprint backlog

Sprint backlog is a [Scrum artifact](https://scrumguides.org/docs/scrumguide/v2020/2020-Scrum-Guide-US.pdf) composed of a sprint goal (why) and product backlog elements selected for the sprint.

Sprint backlog is a plan by and for the developers in order to achieve the sprint goal.


Sprint backlog entries are:

* issues on the *Fed-BioMed Dev* board, except those with a *candidate* label

Sprint backlog is created by the development team during the sprint planning. It can be updated and refined during the sprint (new issues, tasks and functional requirements rewriting) in accordance with the sprint goal.

During the sprint planning, all incomplete entries remaining from the previous sprint's backlog can be:

- kept in the backlog which means they will be continued during next sprint (by keeping them in the *Fed-BioMed Dev* board)
- moved back to the *product backlog* (they won't be continued during next sprint)
- moved to the *attic* (they are now considered obsolete) and closed

During the sprint planning, all complete entries from the previous sprint's backlog:

- should already be closed (if not, close them)
- are removed from the *Fed-BioMed Dev* board


### Proof of concepts

Proof of concept (PoC) are used to experiment new scientific or technical explorations in Fed-BioMed:
PoCs are not bound in time or attached to a sprint. They are closed when they complete or after being stalled for several months.

Proof of concepts are:

* all milestones with a *[PoC]* mark starting their title

PoCs code is not integrated to the next release (no merge). PoCs are not committed to code quality practices (eg: meeting the DoD). When a PoC completes, it may be decided that the PoC functionality:

- will not be implemented: close the PoC milestone
- will be implemented: convert the PoC milestone to a *product backlog* milestone

PoC use branches starting with `poc/` eg `poc/my-short-poc-description`.

PoC is not a Scrum notion.


## Milestones and issues

GitHub milestones and issues are used to keep track of product backlog, sprint backlog and other product items (bugs, proposals, user requests).


### Milestones

Milestones are used to describe mid-term (eg: multi-months) major goals of the project (tasks, functional requirements, user stories).

A milestone is:

* either a proof of concept (PoC)
* or a *product backlog* entry


### Issues

Issues are used to describe smaller goals of the project (tasks, functional requirements, user stories)

An open issue has exactly one type amongst:

* *needs-triage* for new user issues
* *user support*
* a *candidate*
* a *product backlog* entry
* no type, but still member of *Fed-BioMed board*, for a sprint backlog entry

An issue:

* can be created by a user. It must then be labelled as *needs-triage*
* can be created by an individual developer. It must then label as a *candidate*.
* can be moved from *needs-triage* to *user support* or *candidate* by a team developer. The team developer ensures it contains necessary information and is explicit enough. Team developer can also add *misc* labels.
* can be moved to the *product backlog* by the product owner or with explicit validation of the product owner
* can be moved to the sprint backlog (by adding in *Fed-BioMed Dev* board) during sprint planning by the team developers
* is closed and marked as Done in the *Fed-BioMed Dev* board when it is completed.

A closed issue has exactly one type amongst:

* *attic*
* no type, if it was completed (as part of a sprint backlog or as a *candidate*)

An issue can be labelled as *attic* and closed when it is considered obsolete or not relevant.
It then loses its open issue type label (*needs-triage*, *candidate*, *product backlog*) except for *user support* issues (make it easy to browse past user support issues).


### Labels

Zero or more labels are associated to an issue.
We sort labels in several categories:

#### *type* labels:

  - **needs-triage** : A user submits a work request to the team (extension proposal, bug, other request)
  - **user support** : A developer validates a user-submitted issue to be a request for support or for information (if it is a bug report or a work request, then it should rather be a labelled as *candidate*)
  - **candidate** : An individual developer submits a work request to the team (extension proposal, bug, other request) or validates a user-submitted issue
  - **product backlog** : The product owner adds an entry to the product backlog
  - **attic** : The entry is not completed, but is now considered obsolete and closed
  - **(no label)** and part of the *Fed-BioMed Dev* board: The entry is part of the current sprint's backlog
  - **(no label)** and not in the *Fed-BioMed Dev* board: The entry was completed and closed in a previous sprint


#### *status* information:

**IMPORTANT: status information now uses the [*Fed-BioMed Dev*](https://github.com/orgs/fedbiomed/projects/2)**. Labels are not used anymore for status information (*todo*, *doing*, *in review* *done*). **Don't use anymore these labels**.

All sprint backlog issues have one status information in the board.

Issues that are not part of the sprint's backlog only have a status information in the board when they are active (eg: a developer not participating to a sprint, a developer working during intersprint).

  - **Todo** : Issue not started yet (but intention to start soon)
  - **Doing** : Issue implementation in progress
  - **In review** : Issue implementation is finished, a pull request open and is ready for review (or under review)
  - **Done** : Issue is completed, it meets the DoD and **was merged to the next release integration branch**, and belongs to the current sprint's backlog

The *Fed-BioMed Dev* board can be found in the *Projects* field on the right side of the issue.


#### *misc* labels

These are optional label that give additional information on an issue.

- **bug** : This issue is about reporting and resolving a suspected bug
- **improvement** : This label indicates that the created issue relates to the improvement of an existing feature.
- **new feature** : This issue proposes to introduce a new functionality. This probably should not be set in the same issue as a *bug* or *user support*
- **documentation** : Documentation related issue
- **ci/cd**: CI/CD related issue  
- **good first issue** : Nice to pick for a new contributor

Note: some previously existing tags are now removed - *postponed*, *feature*, *improvement*, *intersprint*


#### Example

* an issue with label *bug* + membership of *Fed-BioMed Dev* board + information *Todo* means that this issue is in the current sprint's backlog, that it is not yet started, and that it solves a bug.

* an issue with label *user support* + membership of *Fed-BioMed Dev* board + information *Doing* means that someone is working on the issue, helping a user to use Fed-BioMed (not implementing code)

* an issue with label *candidate* + membership of *Fed-BioMed Dev* board + information *Doing* means that someone is working on the issue, but not as part of a sprint.

* summary :

![Fed-BioMed issues workflow](../../assets/img/fedbiomed_dev_usage_issues.png)


## Other tools

* project file repository (Mybox *Fed-BioMed-tech*)


