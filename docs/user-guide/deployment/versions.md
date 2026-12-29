# Versions

Fed-BioMed stores and checks version numbers for several of its components. 
The [semantics of the versions](https://semver.org/) are as follows:

- different **major** version: incompatibility that results in halting the execution immediately
- different **minor** or **micro** version: backward compatibility, provide a warning message if versions are different

The database of a component follows its own rules: see [Component database](#component-database).

This page tracks the version changes for each component, to provide further information when incompatibilities are
detected.

## Configuration files

- researcher configuration file
- node configuration file
- node state
- researcher breakpoint
- messaging protocol

### Node configuration 2.5.0

Training-plan hashes now always use SHA256. The `hashing_algorithm` and
`allow_default_training_plans` options are removed when loading an older node
configuration. The configured `training_plan_approval` value is preserved.

Note that due to the two-sided nature of the communication, every change to the messaging protocol
is equivalent to a major change.

!!! warning "Messaging protocol incompatible versions"
    In case of version mismatch, the only solution is to upgrade the software to have the same version on researcher
    and all nodes.

## Component database

Each node and researcher keeps its data in one SQLite file, which records its own version. Nodes and researchers have
separate version numbers.

**Stop the component before installing another Fed-BioMed release.** For a node, stop its GUI too. Otherwise the
database is upgraded while they still run the previous release, which may then fail.

After the installation, the first use of the component, even a command such as `dataset list`, upgrades an older
database **without asking for confirmation**. The log then gives the path of a copy of the previous version.

- A **minor** version keeps all the stored information.
- A **major** version may remove or convert some of it. It only comes with a major Fed-BioMed release: read the release
  notes before installing it.

If an upgrade fails, the database is left unchanged, the error gives the reason, and the component does not start.

A component does not start either with a database newer than the installed release. Install the release that last used
it, or [go back](#going-back-to-the-previous-version).

### Going back to the previous version

Before an upgrade, the database is copied next to the original, as `<database>.sqlite.v<version>.bak`. Only the copy of
the latest upgrade is kept.

1. Stop the component. For a node, stop its GUI too.
2. Replace the `.sqlite` file with the copy.
3. Install the previous Fed-BioMed release.

Everything saved since the upgrade is lost.

!!! warning "Protect the copy"
    It holds the same secrets as the database, such as keys and password hashes.

### Database 1.0

First version of the SQLite database, for nodes and researchers.

Before upgrading from Fed-BioMed v6.5 or before:

- **Stop the component**: the node, its GUI, and any researcher notebook, with the version that started them (for a node,
  `fedbiomed node stop`). If one is still running, the migration stops with an error giving its PID: stop it with
  `kill <PID>`, then try again. Processes in another container or on another machine are not detected.
- **On nodes that have used the GUI**, also install the `fedbiomed-node-api` package, even if the GUI is no longer used,
  because its accounts are migrated too: `pip install --upgrade "fedbiomed[gui]"`, or `"fedbiomed[node-api]"` without the
  interface. Otherwise every command stops with an error and nothing is changed: install the package and run the command
  again. The node Docker image already includes it.

The TinyDB files (`.json`) of Fed-BioMed v6.5 and before are migrated automatically, once, the first time the component
is used:

- the component's database and, on a node, the one of its GUI are copied into one `.sqlite` file, which `etc/config.ini`
  then names
- the old files are no longer used and get the prefix `OLD_`. They hold the same secrets as the database: protect them
- the log shows how many rows were migrated, and which ones were skipped and why

A dataset whose data loading plan had been deleted is migrated without it, and the log names it: check it before training.

If the migration fails or is interrupted, the component goes back to its old files, and the next command tries again.
After a forced kill (`kill -9`) or a power cut, the next command first cleans up what was left.

## Upgrading an existing deployment

When upgrading from 6.4.1 to a release with mutual authentication, complete these
steps before resuming experiments:

1. **Upgrade the researcher and every node together.** The messaging protocol must
   match across the federation; see [version 8](#version-8) below.
2. **Review each component's `etc/config.ini`.** For compatibility, loading an older
   configuration without `[authentication]` section, automatically starts the component  with `mutual_authentication = False` and logs a warning at startup. Upgrading does not enable authentication automatically. **Add the section to the file and set the value to `True` on the researcher and every node in a deployment.**
3. **Check the existing certificates.** A researcher certificate registered on a node
   must have a DNS or IP Subject Alternative Name (SAN). Older certificates without
   these names must be regenerated or replaced before enabling mTLS. Prefer names
   that nodes use to reach the researcher; see [names on the researcher certificate](./mutual-tls.md#names-on-the-researcher-certificate).
   Check expiry as well: expired certificates cannot be registered.
4. **Exchange and register certificates through a trusted channel.** The researcher
   registers every node's certificate; each node registers the researcher's certificate.
   Node-to-node registration is not needed. After regenerating or replacing a
   certificate, redistribute it and update existing registrations with `--upsert`.
   Follow the [registration procedure](./mutual-tls.md#2-register-the-received-certificates).
5. **Restart components to apply the changes.** Configuration changes and changes to
   a component's own certificate/key require a restart. Restart each node after
   changing its registered researcher certificate. The researcher picks up changes
   to registered node certificates on subsequent handshakes without a restart.
6. **Verify authentication before training.** Check `fedbiomed node status` on each
   node: the connection should be `connected`, with mutual authentication `On` and
   identity verification `Yes`. See
   [verifying and troubleshooting](./mutual-tls.md#verifying-and-troubleshooting).

### Migrating from bundled VPN deployments

The bundled VPN images, `envs/vpn` deployment files, and `scripts/fedbiomed_vpn`
helper have been removed. Existing deployments using them must plan a transition
to the [standard Docker images](./docker.md) or a native installation; updating the
source checkout does not migrate running containers or their volumes.

Back up and preserve each component's configuration, database, certificates/private
keys, datasets, and experiment files before changing containers. Map the existing
component directories to the standard images' persistent paths (`/fbm-node` and
`/fbm-researcher`), and update dataset mounts and researcher addresses as needed.
Complete the mTLS checklist above and verify the replacement deployment before
retiring the old containers.

If institutional policy requires a VPN, provide it independently of Fed-BioMed.
The [optional Docker VPN guide](./docker-vpn.md) illustrates a third-party setup;
it does not migrate the old VPN configuration, and mTLS remains required.

## Messaging protocol

### Version 9

Version 9 adds the experiment random seed (`random_seed`) to the `TrainRequest` message, and removes `random_seed`
from the training arguments. See [Random Seed](../researcher/experiment.md#random-seed).

### Version 8

Version 8 removes the packaged default node-to-node EC private key. Channel
setup now carries only public material: `ChannelSetupRequest` and `ChannelSetupReply` are in plaintext.

This setup format is incompatible with version 7, which encrypted the initial
exchange with the repository-wide default key. Researchers and all nodes
participating in the same federation must therefore use messaging protocol
version 8 together.

## Researcher breakpoint

### Version 5

Version 5 saves the experiment random seed (`random_seed`) in the breakpoint. Breakpoints of version 4 cannot be
loaded: their training arguments contain `random_seed`, which is no longer a valid training argument.

## Node state

### Version 2.1

Version 2.1 adds the node random state (`random_state`) to the node state, so that the random state of a node continues
from one round to the next. Node states of version 2 can still be loaded: the node is then seeded again from the
experiment random seed.
