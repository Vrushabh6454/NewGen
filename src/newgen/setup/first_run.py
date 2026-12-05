"""First launch: decide whether setup is needed, run the wizard, save what the user chose."""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass

from newgen.config import secrets
from newgen.config.paths import source_root
from newgen.config.settings import Settings

logger = logging.getLogger(__name__)


@dataclass
class SetupChoices:
    mode: str                  # local | cloud | both
    provider: str = ""         # cloud provider id (catalog.PROVIDERS)
    api_key: str = ""
    model: str = ""
    base_url: str = ""
    jev_key: str = ""
    primary: str = "local"     # both: which model goes first
    gpu_layers: int = -1


def needs_setup(settings: Settings) -> bool:
    """The installed app runs setup once. A source checkout configured by a .env file skips it."""
    if settings.setup_complete:
        return False
    root = source_root()
    return not (root is not None and (root / ".env").is_file())


def save_choices(choices: SetupChoices) -> Settings:
    """Keys to Windows Credential Manager, everything else to ~/.newgen/config.json."""
    from newgen.setup.downloads import chat_model_path

    settings = Settings.load()
    settings.llm_mode = choices.mode
    uses_cloud = choices.mode in ("cloud", "both")
    settings.cloud_provider = choices.provider if uses_cloud else ""
    settings.cloud_model = choices.model if uses_cloud else ""
    settings.cloud_base_url = choices.base_url if uses_cloud else ""
    settings.agent_primary = {"local": "local", "cloud": "cloud"}.get(choices.mode, choices.primary)
    if choices.mode in ("local", "both"):
        settings.local_chat_model_path = str(chat_model_path())
        settings.local_server_gpu_layers = choices.gpu_layers
    settings.setup_complete = True

    if uses_cloud and not secrets.set_secret(secrets.CLOUD_API_KEY, choices.api_key):
        raise RuntimeError("Could not save the cloud API key to Windows Credential Manager.")
    if choices.jev_key and not secrets.set_secret(secrets.JEV_API_KEY, choices.jev_key):
        raise RuntimeError("Could not save the Jev API key to Windows Credential Manager.")
    settings.save()
    logger.info("Setup saved: mode=%s provider=%s model=%s primary=%s", settings.llm_mode,
                settings.cloud_provider or "-", settings.cloud_model or "-", settings.agent_primary)
    return Settings.load()


def ensure_setup(force: bool = False) -> bool:
    """Run the setup wizard if needed. Returns False if the user closed it without finishing."""
    settings = Settings.load()
    if not force and not needs_setup(settings):
        return True
    from PyQt6.QtWidgets import QApplication

    from newgen.setup.wizard import SetupWizard

    app = QApplication.instance() or QApplication(sys.argv)
    wizard = SetupWizard(settings)
    wizard.show()
    wizard.raise_()
    wizard.activateWindow()
    app.exec()
    return wizard.finished_ok
