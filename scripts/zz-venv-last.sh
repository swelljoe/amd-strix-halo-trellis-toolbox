#!/usr/bin/env bash
# Re-assert the venv ahead of anything the user's dotfiles prepended to PATH.
case ":$PATH:" in
  *":/opt/venv/bin:"*) ;;
  *) export PATH="/opt/venv/bin:$PATH" ;;
esac
