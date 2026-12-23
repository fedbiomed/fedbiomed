# This file is originally part of Fed-BioMed
# SPDX-License-Identifier: Apache-2.0


"""Common CLI Modules

This module includes common CLI methods and parser extension

"""

import argparse
import os
import sys
import tempfile
from abc import ABC, abstractmethod
from typing import Dict, List

from fedbiomed.common.certificate_manager import (
    CertificateManager,
    certificate_san_names,
    generate_component_certificate,
    validate_certificate_pair,
    write_certificate_pair,
)
from fedbiomed.common.config import Config
from fedbiomed.common.constants import (
    ComponentType,
    __version__,
)
from fedbiomed.common.db import get_sqlite_path
from fedbiomed.common.db_migrations import (
    get_versions,
    needs_major_upgrade,
    upgrade_database,
)
from fedbiomed.common.exceptions import FedbiomedError
from fedbiomed.common.logger import logger
from fedbiomed.common.utils import (
    get_all_existing_certificates,
    get_all_existing_config_files,
    get_component_config,
    get_existing_component_db_paths,
    get_method_spec,
    read_file,
)

RED = "\033[1;31m"  # red
YLW = "\033[1;33m"  # yellow
GRN = "\033[1;32m"  # green
NC = "\033[0m"  # no color
BOLD = "\033[1m"


class CLIArgumentParser:
    def __init__(self, subparser: argparse.ArgumentParser, parser=None):
        self._subparser = subparser
        # Parser that is going to be add using subparser
        self._parser = None

        self._main_parser = parser

    def default(self, args: argparse.Namespace = None) -> None:
        """Default function for subparser command"""

        self._parser.print_help()

        return None


class ComponentDirectoryAction(ABC, argparse.Action):
    """Action for the argument config

    This action class gets the config file name and set config object before
    executing any command.
    """

    _component: ComponentType

    def __call__(self, parser, namespace, values: str, option_string=None) -> None:
        """When argument is called"""

        if values is None:
            values = self.default

        if not set(["--help", "-h"]).intersection(set(sys.argv)):
            self._create_config(values)

        setattr(namespace, self.dest, values)

    @abstractmethod
    def set_component(self, component_dir: str) -> None:
        """Implements configuration import

        Args:
            component_dir: Name of the config file for the component
        """

    def _create_config(self, component_dir: str):
        """Sets configuration
        Args:
           config_file: Name of the config file that is activated
        """
        print(f"\n# {GRN}Using component located at:{NC} {BOLD}{component_dir}{NC} #")

        cdir = os.path.abspath(component_dir)

        if not os.path.isdir(cdir) and "-y" not in sys.argv:
            print(
                f"{BOLD}Action Needed{NC}: Action execution for a component not existing. "
                f"The component directory is not existing in the path {cdir}. \n"
                "Do you want to create this component to continue: (y/N)"
            )
            x = input()

            if not x.lower() == "y":
                sys.exit("Operation is called.")
            else:
                print(f"{GRN}Creating component directory:{NC}{cdir}")

        self.set_component(component_dir)

        # this may be changed on command line or in the config_node.ini


class CommonCLI:
    _arg_parsers_classes: List[type] = []
    _arg_parsers: Dict[str, CLIArgumentParser] = {}

    config: Config

    def __init__(self) -> None:
        self._parser: argparse.ArgumentParser = argparse.ArgumentParser(
            prog="fedbiomed", formatter_class=argparse.RawTextHelpFormatter
        )

        self._subparsers = self._parser.add_subparsers()
        self._description: str = ""
        self._args = None
        self._path_action: ComponentDirectoryAction | None = None
        if os.environ.get("FBM_DEBUG", "").lower() in ("1", "true", "yes"):
            logger.setLevel("DEBUG")
        else:
            logger.setLevel("INFO")

    @property
    def parser(self) -> argparse.ArgumentParser:
        """Gets parser for CLI

        Returns:
            Main argument parser object
        """
        return self._parser

    @property
    def subparsers(self):
        """Gets subparsers of common cli

        Returns:
          Subparsers of CLI parser
        """
        return self._subparsers

    @property
    def description(self) -> str:
        """Gets description of CLI

        Returns:
            Description (Intro) for the CLI
        """
        return self._description

    @property
    def arguments(self) -> argparse.Namespace:
        """Gets global parser arguments

        Returns:
            Parser arguments
        """
        return self._args

    @description.setter
    def description(self, value: str) -> str:
        """Sets description for parser

        Args:
            value: Description or Intro for the CLI

        Returns:
            The description set
        """
        self._description = value
        self._parser.description = value

        return self._description

    @staticmethod
    def error(message: str) -> None:
        """Prints given error message

        Args:
            message: Error message
        """
        print(f"{RED}ERROR:{NC}")
        print(f"{BOLD}{message}{NC}")
        logger.critical(message)
        sys.exit(1)

    @staticmethod
    def success(message: str) -> None:
        """Prints given message with success tag

        Args:
            message: Message to print as successful operation
        """
        print(f"{GRN}Operation successful! {NC}")
        print(f"{BOLD}{message}{NC}")

    def initialize_optional(self):
        """Initializes optional subparser

        Optional subparsers are not going to be visible for the CLI that are
        inherited from CommonCLI class as long as `intialize_optional` method
        is not executed.
        """

        self.initialize_magic_dev_environment_parsers()
        self.initialize_version()

    def initialize(self):
        """Initializes parser classes and common parser for child classes.

        This parser classes will be added by child classes.
        """

        self._parser.add_argument("-y", action="store_true")

        for arg_parser in self._arg_parsers_classes:
            p = arg_parser(self._subparsers, self._parser)
            p.initialize()
            self._arg_parsers.update({arg_parser.__name__: p})

        self.initialize_certificate_parser()
        self.initialize_database_parser()

    def initialize_database_parser(self):
        """Adds the commands on the version of the component's database."""
        database_parser = self._subparsers.add_parser(
            "database", help="Shows or upgrades the version of the component's database"
        )
        database_parser.set_defaults(
            func=lambda args: database_parser.print_help(), opens_database=False
        )
        commands = database_parser.add_subparsers(title="Subcommands")
        commands.add_parser(
            "status",
            help="Shows the version of the database and the upgrades it needs. Exits 1 "
            "when the component can not start with it.",
        ).set_defaults(func=self._database_status)
        commands.add_parser(
            "upgrade",
            help="Upgrades the database to the version this software needs, major "
            "versions included. Stop the component first.",
        ).set_defaults(func=self._upgrade_database)

    def initialize_version(self):
        """Initializes argument parser for common options."""
        self._parser.add_argument(
            "--version",
            "-v",
            action="version",
            version=str(__version__),
            help="Print software version",
        )

    def initialize_magic_dev_environment_parsers(self) -> None:
        """Initializes argument parser for the option to create development environment."""
        magic = self._subparsers.add_parser(
            "certificate-dev-setup",
            description="Prepares development environment by registering certificates "
            "of each component found directly under the given directory. This setup "
            "requires to have one 'researcher' and at least 2 nodes.",
            help="Prepares development environment by registering certificates of each "
            "component found directly under the given directory.",
        )
        magic.add_argument(
            "--path",
            "-p",
            nargs="?",
            default=".",
            metavar="COMPONENTS_DIRECTORY",
            help="The directory the components are located in, absolute or relative "
            "to the path where CLI is executed. Only its first level is inspected. "
            "Defaults to the path where CLI is executed.",
        )
        magic.add_argument(
            "--prune",
            action="store_true",
            help="Deletes every certificate already registered in each component "
            "before registering the ones found under the path, so a component that "
            "left the federation stops being trusted. Without it, existing "
            "registrations are left as they are.",
        )
        magic.add_argument(
            "--enable-mutual-authentication",
            action="store_true",
            help="Sets `[authentication] mutual_authentication` to True in the "
            "configuration of every component, once their certificates are "
            "registered. Components already running have to be restarted to pick it up.",
        )
        magic.set_defaults(func=self._create_magic_dev_environment)

    def initialize_certificate_parser(self):
        """Common arguments"""

        # Add certificate sub parser (sub-command)
        certificate_parser = self._subparsers.add_parser(
            "certificate",
            help="Command to manage certificates in node and researcher components. "
            "Please see 'certificate --help' for more information.",
            prog="fedbiomed [ node | researcher ] [--path [COMPONENT_DIRECTORY]] certificate",
        )

        def print_help(args):
            certificate_parser.print_help()

        certificate_parser.set_defaults(func=print_help)

        # Create sub parser under `certificate` command
        certificate_sub_parsers = certificate_parser.add_subparsers(
            description="Commands that can be used with the option `certificate`",
            title="Subcommands",
        )
        # Kept so that a component CLI can add the certificate commands only it has.
        self._certificate_sub_parsers = certificate_sub_parsers

        register_parser = certificate_sub_parsers.add_parser(
            "register",
            help="Register certificate of specified component. Please run 'fedbiomed' "
            "[COMPONENT SPECIFICATION] certificate register --help'",
        )  # command register

        list_parser = certificate_sub_parsers.add_parser(
            "list", help="Lists registered certificates"
        )  # command list
        delete_parser = certificate_sub_parsers.add_parser(
            "delete", help="Deletes specified certificate from database"
        )  # command delete

        # Command `certificate generate`
        generate = certificate_sub_parsers.add_parser(
            "generate",
            help="Generates the certificate of the current component, where its "
            "configuration expects it. Refuses to replace an existing one unless "
            "'--force' is given.\n"
            "Certificate are here referring to the public certificate and its associated private key "
            "(the latter should remain secret and not shared to other parties).",
        )

        # Command `certificate replace`
        replace = certificate_sub_parsers.add_parser(
            "replace",
            help="Installs a certificate and its private key as this component's own, "
            "where its configuration expects them. For a certificate issued elsewhere, "
            "by a certificate authority rather than by 'certificate generate'. "
            "Refuses to overwrite the backup of a previous pair unless '--force' is "
            "given.",
        )

        # Command `certificate registration-instructions`
        prepare = certificate_sub_parsers.add_parser(
            "registration-instructions",
            help="Prepares certificate of current component to send other FL participant"
            " through trusted channel.",
        )

        register_parser.set_defaults(func=self._register_certificate)
        list_parser.set_defaults(func=self._list_certificates)
        delete_parser.set_defaults(func=self._delete_certificate)
        generate.set_defaults(func=self._generate_certificate)
        replace.set_defaults(func=self._replace_certificate)
        prepare.set_defaults(func=self._prepare_certificate_for_registration)

        # Add arguments
        register_parser.add_argument(
            "-pk",
            "--public-key",
            metavar="PUBLIC_KEY",
            type=str,
            nargs="?",
            required=True,
            help="Certificate/key that will be registered",
        )

        register_parser.add_argument(
            "-ci",
            "--component-id",
            metavar="PUBLIC_ID",
            type=str,
            nargs="?",
            required=False,
            help="ID of the component to which the certificate is to be registered. "
            "Optional when the certificate embeds its identity; required otherwise.",
        )

        register_parser.add_argument(
            "--upsert",
            action="store_true",
            help="Updates if certificate of given component id is already existing.",
        )

        replace.add_argument(
            "-pk",
            "--public-key",
            metavar="PUBLIC_KEY",
            type=str,
            nargs="?",
            required=True,
            help="Certificate this component presents to the others.",
        )

        replace.add_argument(
            "-sk",
            "--private-key",
            metavar="PRIVATE_KEY",
            type=str,
            nargs="?",
            required=True,
            help="Private key of that certificate, unencrypted and in PEM format. It "
            "stays on this component and is shared with no other party.",
        )

        replace.add_argument(
            "--force",
            action="store_true",
            help="Replaces the certificate even though a backup of a previous pair "
            "exists. A single backup is kept, so the pair it holds is lost.",
        )

        generate.add_argument(
            "--force",
            action="store_true",
            help="Replaces an existing certificate. The previous private key is lost, "
            "so every party holding the old certificate has to register the new one.",
        )

        generate.add_argument(
            "--san",
            type=str,
            action="append",
            metavar="HOST",
            help="A further host name or IP address nodes reach this researcher at, "
            "repeatable. The configured server host is always included, and naming any "
            "loopback form issues the certificate for all of them.",
        )

    def _create_magic_dev_environment(self, args: argparse.Namespace):
        """Registers, in every local component, the certificates it must trust.

        Performs locally what components otherwise exchange by hand: a researcher
        registers the node certificates, a node registers the researcher's.
        Certificates of a component's own type are skipped — a component never
        registers its own kind, and registration would refuse them.

        `--prune` clears each component's registrations before writing the new ones,
        so the trust stores describe the components currently under the path and
        nothing else. Without it, what is already registered is kept.

        Args:
            args: Arguments that are passed after `certificate-dev-setup` command
        """

        path = os.path.abspath(args.path)
        db_paths = get_existing_component_db_paths(path)
        certificates = get_all_existing_certificates(path)

        component_types = {c["component_id"]: c["component_type"] for c in certificates}
        researchers = [
            component_id
            for component_id, type_ in component_types.items()
            if type_ == ComponentType.RESEARCHER.name
        ]
        nodes = [
            component_id
            for component_id, type_ in component_types.items()
            if type_ == ComponentType.NODE.name
        ]

        # One researcher because a node pins exactly one; two nodes because that is
        # the smallest federation worth setting up. Nothing is written otherwise.
        if len(researchers) != 1 or len(nodes) < 2:
            CommonCLI.error(
                "`certificate-dev-setup` sets up one researcher and at least two "
                f"nodes. Found {len(researchers)} researcher(s) "
                f"({', '.join(researchers) or 'none'}) and {len(nodes)} node(s) "
                f"({', '.join(nodes) or 'none'}) in {path}."
            )

        # Components are known by the directory they were created in, so the log
        # reads in those terms rather than in ids
        component_dirs = {
            id_: os.path.basename(os.path.dirname(os.path.dirname(db_path)))
            for id_, db_path in db_paths.items()
        }

        # A registration the run refused to replace, by the component holding it
        outdated = []

        for id_, db_path in db_paths.items():
            print(f"{NC}{BOLD}# Trust store of {component_dirs[id_]} ({id_}){NC}")
            # Opened as the component it belongs to, so each registration below is
            # held to the rules of the one receiving it
            certificate_manager = CertificateManager(
                db_path=db_path, component_type=component_types[id_]
            )
            # Rebuilt from the components found under the path: whoever is no
            # longer there stops being trusted, which keeping the registrations
            # would hide.
            if args.prune:
                for registered in certificate_manager.list():
                    stale = registered["component_id"]
                    certificate_manager.delete(component_id=stale)
                    print(
                        f"Certificate of {component_dirs.get(stale, stale)} has "
                        "been deleted."
                    )

            for certificate in certificates:
                # A component does not register its own kind, which is expected
                # rather than an error
                if certificate["component_type"] == component_types[id_]:
                    continue

                # Falls back to the id: a missing label must not fail a correct
                # registration
                owner = component_dirs.get(
                    certificate["component_id"], certificate["component_id"]
                )

                # Nothing survives a prune, so this is what a run without one
                # keeps: a registration that no longer matches the served
                # certificate breaks the handshake, so it is called out rather
                # than kept quietly.
                registered = certificate_manager.get(certificate["component_id"])
                if registered:
                    if registered["certificate"] == certificate["certificate"]:
                        print(f"Certificate of {owner} is already registered.")
                    else:
                        print(
                            f"{YLW}Certificate of {owner} is registered but "
                            f"differs from the one it serves.{NC}"
                        )
                        outdated.append(f"{owner} on {component_dirs[id_]}")
                    continue

                # Registered through the entry point `certificate register`
                # uses, so this setup cannot write a state that command would
                # refuse.
                try:
                    certificate_manager.register(
                        certificate=certificate["certificate"],
                        component_id=certificate["component_id"],
                    )
                except FedbiomedError as e:
                    CommonCLI.error(
                        "Can not register certificate for "
                        f"{certificate['component_id']}: {e}"
                    )

                print(f"Certificate of {owner} has been registered.")

        if outdated:
            CommonCLI.error(
                "Registrations that no longer match the certificate the component "
                f"serves were kept, so the federation in {path} is not ready: "
                f"{', '.join(outdated)}. Run with `--prune` to rebuild them."
            )

        # Enforced only once the certificates are in place: a component that
        # demands mutual authentication without them refuses every connection.
        if args.enable_mutual_authentication:
            for config_path in get_all_existing_config_files(path):
                config = get_component_config(config_path)
                if not config.has_section("authentication"):
                    config.add_section("authentication")

                # Rewriting would only cost the file its comments, which
                # configparser drops
                if config.getboolean(
                    "authentication", "mutual_authentication", fallback=False
                ):
                    continue

                config.set("authentication", "mutual_authentication", "True")
                with open(config_path, "w", encoding="UTF-8") as file_:
                    config.write(file_)

            print("Mutual authentication enforced in every component.")

        CommonCLI.success(
            f"Federation of 1 researcher and {len(nodes)} nodes has been set up "
            f"in {path}"
        )

    def _generate_certificate(self, args: argparse.Namespace):
        """Generates the certificate and private key of the current component.

        Written to the paths the component's configuration already points at, so
        the result is the pair it serves. Replacing an existing one requires
        `--force`: the previous private key stops being the component's identity,
        and every party holding the old certificate has to register the new one.

        Args:
            args: Arguments that are passed after `certificate generate` command
        """
        certificate_path = self.config.getpath("certificate", "public_key")
        private_key_path = self.config.getpath("certificate", "private_key")

        # Only a researcher configuration declares a host; what the certificate is
        # issued for is decided in `generate_component_certificate`
        is_researcher = self.config.COMPONENT_TYPE == ComponentType.RESEARCHER.name
        host = self.config.get("server", "host") if is_researcher else None

        if is_researcher and not args.san:
            logger.info(
                f"No '--san' given: issuing the certificate for the server host "
                f"'{host}' read from {self.config.config_path}, and no other name."
            )

        existing = [
            path
            for path in (private_key_path, certificate_path)
            if os.path.isfile(path)
        ]
        if existing and not args.force:
            CommonCLI.error(
                f"Certificate already exists: {', '.join(existing)}. Use '--force' to "
                "replace it."
            )

        try:
            # Generated aside and then written over the configured paths, so that a
            # configuration naming any file gets its own file back.
            with tempfile.TemporaryDirectory() as directory:
                key, pem = generate_component_certificate(
                    component_type=self.config.COMPONENT_TYPE,
                    component_id=self.config.get("default", "id"),
                    folder=directory,
                    name="certificate",
                    host=host,
                    extra_san=args.san,
                )
                certificate, private_key = read_file(pem), read_file(key)

            backups = write_certificate_pair(self.config, certificate, private_key)
        except FedbiomedError as e:
            CommonCLI.error(f"Can not generate certificate. Please see: {e}")
        except OSError as e:
            CommonCLI.error(f"Can not write the new certificate: {e}")

        CommonCLI.success("Certificate has been successfully generated\n")

        print(
            f"{BOLD}Certificate and private key are saved in{NC}\n"
            f"{certificate_path}\n"
            f"{private_key_path}\n"
        )
        displaced = [path for path in backups.values() if path]
        if displaced:
            print(f"{BOLD}The pair replaced is kept in{NC}\n" + "\n".join(displaced))
        print(
            f"\n{YLW}IMPORTANT:{NC}\n"
            f"{BOLD}Since the certificate is renewed please ask other parties to "
            "register your new certificate. A running component keeps serving the "
            f"certificate it read when it started: restart it.{NC}\n"
        )

    def _replace_certificate(self, args: argparse.Namespace):
        """Installs a supplied pair as this component's certificate and private key.

        For a certificate issued outside Fed-BioMed, which `certificate generate`
        cannot produce. The pair is validated together before anything on disk is
        touched, so one the component could not serve is refused while the pair it
        currently serves still stands.

        Args:
            args: Arguments that are passed after `certificate replace` command
        """
        # A single backup is kept, so overwriting it loses the pair it holds
        existing = [
            f"{path}.bak"
            for path in (
                self.config.getpath("certificate", "private_key"),
                self.config.getpath("certificate", "public_key"),
            )
            if os.path.isfile(f"{path}.bak")
        ]
        if existing and not args.force:
            CommonCLI.error(
                f"A backup of a previous pair already exists: {', '.join(existing)}. "
                "Replacing the certificate overwrites it with the pair in place now, "
                "and the pair it holds is lost. Use '--force' to replace it anyway."
            )

        try:
            certificate = read_file(args.public_key)
            private_key = read_file(args.private_key)
        except FedbiomedError as e:
            CommonCLI.error(f"Can not read the certificate or the private key: {e}")

        try:
            validate_certificate_pair(
                certificate, private_key, self.config.get("default", "id")
            )
        except FedbiomedError as e:
            CommonCLI.error(str(e))

        # Nodes refuse to register a researcher certificate that states no host
        is_researcher = self.config.COMPONENT_TYPE == ComponentType.RESEARCHER.name
        if is_researcher and not certificate_san_names(certificate):
            CommonCLI.error(
                "The certificate states no host: its Subject Alternative Name carries "
                "no host name and no address, so no node can verify this researcher "
                "with it. Install a certificate issued for the hosts nodes reach it at."
            )

        try:
            backups = write_certificate_pair(self.config, certificate, private_key)
        except OSError as e:
            CommonCLI.error(f"Can not write the new certificate: {e}")

        CommonCLI.success("The certificate has been replaced\n")

        print(
            f"{BOLD}Certificate and private key are saved in{NC}\n"
            f"{self.config.getpath('certificate', 'public_key')}\n"
            f"{self.config.getpath('certificate', 'private_key')}\n"
        )
        displaced = [path for path in backups.values() if path]
        if displaced:
            print(f"{BOLD}The pair replaced is kept in{NC}\n" + "\n".join(displaced))
        print(
            f"\n{YLW}IMPORTANT:{NC}\n"
            f"{BOLD}Please ask other parties to register your new certificate. A "
            "running component keeps serving the certificate it read when it "
            f"started: restart it.{NC}\n"
        )

    def _open_certificate_manager(self) -> CertificateManager:
        """Opens this component's certificate manager."""
        return CertificateManager(
            db_path=self.config.getpath("default", "db"),
            component_type=self.config.COMPONENT_TYPE,
        )

    def _register_certificate(self, args: argparse.Namespace):
        """Registers certificate with given parameters

        Args:
            args: Parser arguments
        """
        try:
            component_id = self._open_certificate_manager().register_certificate(
                certificate_path=args.public_key,
                component_id=args.component_id,
                upsert=args.upsert,
            )
        except FedbiomedError as exp:
            print(exp)
            sys.exit(1)

        print(f"{GRN}Success!{NC}")
        print(
            f"{BOLD}Certificate has been successfully registered for component: "
            f"{component_id}.{NC}"
        )

    def _list_certificates(self, args: argparse.Namespace):
        """Lists saved certificates"""
        print(f"{GRN}Listing registered certificates...{NC}")

        self._open_certificate_manager().list(verbose=True)

    def _delete_certificate(self, args: argparse.Namespace):
        """Removes a registered certificate chosen from a prompt."""
        certificate_manager = self._open_certificate_manager()
        certificates = certificate_manager.list(verbose=False)

        if not certificates:
            print("No certificate is registered.")
            return

        msg = "Select the certificate to delete:\n"
        msg += "\n".join(
            f"{i}) {d['component_id']}" for i, d in enumerate(certificates, 1)
        )
        msg += "\nSelect: "
        answer = input(msg)
        if not answer.isdigit() or not 1 <= int(answer) <= len(certificates):
            CommonCLI.error(f"Invalid option `{answer}`.")
        component_id = certificates[int(answer) - 1]["component_id"]

        certificate_manager.delete(component_id=component_id)

        CommonCLI.success(
            f"Certificate for '{component_id}' has been successfully removed"
        )
        # A node pins its certificate at startup; the researcher re-reads
        if self.config.COMPONENT_TYPE == ComponentType.NODE.name:
            print(
                f"{YLW}A running node keeps using the certificate it read when it "
                f"started: restart the node for this deletion to take effect.{NC}"
            )

    def _prepare_certificate_for_registration(self, args: argparse.Namespace):
        """Prints this component's certificate and how other components register it."""

        certificate = read_file(self.config.getpath("certificate", "public_key"))

        print("Hi There! \n\n")
        print("Please find following certificate to register \n")
        print(certificate)

        print(
            f"{BOLD}Please follow the instructions below to register this certificate:{NC}\n\n"
        )

        # A component registers the certificates of the other kind, never of its own,
        # so these instructions are for the opposite component to follow.
        registers_on = (
            ComponentType.RESEARCHER.name
            if self.config.COMPONENT_TYPE == ComponentType.NODE.name
            else ComponentType.NODE.name
        ).lower()

        print(" 1- Copy certificate content into a file e.g 'example_node.pem'")
        print(f" 2- On each {registers_on}, run:")
        print(
            f"      fedbiomed {registers_on} certificate register "
            "-pk [PATH WHERE CERTIFICATE IS SAVED]"
        )
        print(
            f"    from the directory the component lives in (default 'fbm-"
            f"{registers_on}'), or add '--path [COMPONENT_DIRECTORY]' right after "
            f"'fedbiomed {registers_on}' to point at it."
        )
        print(
            "    Add '--upsert' when a certificate of this component is already "
            "registered there, e.g. after a renewal."
        )
        component_id = self.config.get("default", "id")
        # `-ci` is optional only while the certificate is one Fed-BioMed issued: its
        # `CN=` counts as a component id under `O=Fed-BioMed`, which a CA does not set.
        print(
            f"\n{BOLD}`-ci` is only needed for a certificate issued outside "
            "Fed-BioMed, which embeds no component id. Register such a one with "
            f"`-ci {component_id}`.{NC}"
        )
        print(
            f"{BOLD}Registering does not enable mutual authentication by itself: "
            "set `[authentication] mutual_authentication = True` in the "
            f"configuration of this component and of every {registers_on}, then "
            f"restart them.{NC}"
        )

    def _print_versions(self) -> tuple[str, str | None, dict[str, str]]:
        """Prints the versions of the component's database.

        Returns:
            As `db_path`, the path of the SQLite file.
            As `current`, its version, or None if it does not exist.
            As `pending`, the description of each version to apply.
        """
        db_path = get_sqlite_path(self.config.getpath("default", "db"))
        current, pending = get_versions(db_path)
        print(f"Database:         {db_path}")
        print(f"Current version:  {current or 'none, not created yet'}")
        print(f"Required version: {list(pending)[-1] if pending else current}")
        if current and pending:
            print("\nVersions to apply:")
            for version, description in pending.items():
                print(f"  {version}  {description}")
        return db_path, current, pending

    def _database_status(self, args: argparse.Namespace):
        """Shows whether the component can start with its database."""
        _, current, pending = self._print_versions()
        if current is None:
            print("\nThe database is created when the component starts.")
        elif not pending:
            print("\nThe database is up to date.")
        elif needs_major_upgrade(current, pending):
            print(
                f"\n{YLW}A major upgrade is needed before the component can start.{NC} "
                "Read the release notes, then run `database upgrade`."
            )
            sys.exit(1)
        else:
            print("\nThe database is upgraded when the component starts.")

    def _upgrade_database(self, args: argparse.Namespace):
        """Upgrades the component's database, once the operator confirms."""
        db_path, current, pending = self._print_versions()
        if current is None or not pending:
            print("\nNothing to upgrade.")
            return

        if self._is_running():
            CommonCLI.error("The component is running. Stop it, then try again.")

        print(
            f"\n{BOLD}Every process of this component must be stopped, the GUI "
            f"included.{NC} The database is copied before the upgrade."
        )
        if not args.y and input("Upgrade the database? (y/N) ").lower() != "y":
            print("The database was not changed.")
            sys.exit(1)

        try:
            upgrade_database(db_path, allow_major=True)
        except FedbiomedError as exp:
            CommonCLI.error(str(exp))
        CommonCLI.success(f"The database is at version {list(pending)[-1]}.")

    def _is_running(self) -> bool:
        """Whether the component is known to be running."""
        return False

    def _open_component(self, args: argparse.Namespace) -> None:
        """Prepares what the parsed command acts on, once the configuration is set."""

    def parse_args(self, args_=None):
        """Parse arguments after adding the arguments

        !!! warning "Attention"
                Please make sure this method is called after all necessary arguments are set
        """
        args, unknown_args = self._parser.parse_known_args(args_)
        if hasattr(args, "func"):
            if self._path_action is not None and getattr(self, "config", None) is None:
                self._path_action._create_config(self._path_action.default)
            self._open_component(args)
            specs = get_method_spec(args.func)
            if specs:
                # If default function has 2 arguments
                if len(specs) > 1:
                    return args.func(args, unknown_args)

                # Run parser_args to raise error for unrecognized arguments
                if unknown_args:
                    args = self._parser.parse_args(args_)
                args.func(args)
            else:
                # Raise for unrecognized arguments
                if unknown_args:
                    self._parser.parse_args(args_)
                args.func()
        else:
            self._parser.print_help()
