#!/usr/bin/env bash
# Removes what install.sh installed - the same as `install.sh --uninstall`:
#   sudo ./packaging/uninstall.sh [--purge] [--user|--system] [--prefix DIR] [--dry-run]
exec "$(dirname "${BASH_SOURCE[0]}")/install.sh" --uninstall "$@"
