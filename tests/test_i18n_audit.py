"""The translation audit is a gate, so each failure mode has a test.

The audit exists because "the string is already English" stopped meaning
"nothing to translate": a hardcoded label, a stale template, an empty Spanish
entry and a placeholder typo all render as something the user did not ask for,
and none of them raises at runtime. These tests pin the five checks, the
gettext file reader they share, the extraction walker, and the wiring that
makes the gate run in ``tools/check.py`` and in pre-commit.
"""

from __future__ import annotations

import importlib
import tomllib
from pathlib import Path

import pytest
import yaml
from tools.i18n import audit, po
from tools.i18n.extract import iter_source_messages

ROOT = Path(__file__).resolve().parents[1]

TEMPLATE_REL = "src/polyx/locales/messages.pot"
CATALOG_REL = "src/polyx/locales/es/LC_MESSAGES/messages.po"


def _write_tree(root: Path, files: dict[str, str]) -> Path:
    for relative, text in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return root


def _header() -> str:
    return 'msgid ""\nmsgstr ""\n"Content-Type: text/plain; charset=UTF-8\\n"\n\n'


def _pot(entries: str) -> str:
    return _header() + entries


def _catalog(entries: str) -> str:
    return _header() + entries


def _entry(msgid: str, msgstr: str, *, location: str = "src/polyx/app.py:3") -> str:
    return f'#: {location}\nmsgid "{msgid}"\nmsgstr "{msgstr}"\n\n'


# ---------------------------------------------------------------------------
# PO reader.
# ---------------------------------------------------------------------------


def test_po_reader_understands_plurals_contexts_locations_and_flags():
    text = (
        _header()
        + "#: src/polyx/app.py:3 src/polyx/other.py:9\n"
        + 'msgid "Open"\nmsgstr "Abrir"\n\n'
        + '#: src/polyx/app.py:5\nmsgctxt "verb"\nmsgid "Close"\nmsgstr "Cerrar"\n\n'
        + '#: src/polyx/app.py:7\nmsgid "%(count)d image"\nmsgid_plural "%(count)d images"\n'
        + 'msgstr[0] "%(count)d imagen"\nmsgstr[1] "%(count)d imágenes"\n\n'
        + '#, fuzzy\n#: src/polyx/app.py:9\nmsgid "Later"\nmsgstr "Luego"\n\n'
        + '#~ msgid "Gone"\n#~ msgstr "Ido"\n'
    )

    entries = po.parse_po(text)

    by_id = {entry.msgid: entry for entry in entries if entry.msgid}
    assert by_id["Open"].msgstr == "Abrir"
    assert by_id["Open"].locations == [("src/polyx/app.py", 3), ("src/polyx/other.py", 9)]
    assert by_id["Close"].context == "verb"
    assert by_id["%(count)d image"].msgid_plural == "%(count)d images"
    assert by_id["%(count)d image"].msgstr_plural == {
        0: "%(count)d imagen",
        1: "%(count)d imágenes",
    }
    assert by_id["Later"].fuzzy
    assert by_id["Gone"].obsolete


def test_po_reader_joins_multiline_strings_and_decodes_escapes():
    text = (
        _header() + 'msgid "A very long "\n"message\\nwith a tab\\there"\nmsgstr "Uno "\n"largo"\n'
    )

    entry = po.parse_po(text)[1]

    assert entry.msgid == "A very long message\nwith a tab\there"
    assert entry.msgstr == "Uno largo"


def test_po_reader_extracts_named_and_positional_placeholders():
    assert po.format_placeholders("%(count)d of %(total)d") == {"count", "total"}
    assert po.format_placeholders("%d images") == {"%d"}
    assert po.format_placeholders("100%% sure") == set()


def test_po_reader_extracts_placeholders_with_width_and_precision():
    """A width or precision is part of the specifier, not a different token."""
    assert po.format_placeholders("%(done)6.1f/%(total)6.1f MB") == {"done", "total"}
    assert po.format_placeholders("%(pct)3d%%") == {"pct"}
    assert po.format_placeholders("%(value)-10.2f μm") == {"value"}
    assert po.format_placeholders("%(name)+08s") == {"name"}


# ---------------------------------------------------------------------------
# Extraction walker.
# ---------------------------------------------------------------------------


def test_extraction_walker_covers_every_keyword():
    source = (
        "from polyx.core.i18n import _, N_, lazy, ngettext, pgettext, npgettext\n"
        'a = _("Open")\n'
        'b = N_("Marked")\n'
        'c = lazy("Deferred")\n'
        'd = ngettext("%(n)d image", "%(n)d images", 2)\n'
        'e = pgettext("verb", "Close")\n'
        'f = npgettext("verb", "%(n)d box", "%(n)d boxes", 2)\n'
    )

    found = {
        (message.function, message.message, message.context)
        for message in iter_source_messages(source)
    }

    assert found == {
        ("_", "Open", None),
        ("N_", "Marked", None),
        ("lazy", "Deferred", None),
        ("ngettext", ("%(n)d image", "%(n)d images"), None),
        ("pgettext", "Close", "verb"),
        ("npgettext", ("%(n)d box", "%(n)d boxes"), "verb"),
    }


def test_extraction_walker_sees_calls_nested_in_f_strings():
    source = "html = f\"<h3>{_('Methods')}</h3>\"\n"

    assert [message.message for message in iter_source_messages(source)] == ["Methods"]


# ---------------------------------------------------------------------------
# Stale template.
# ---------------------------------------------------------------------------


def test_stale_template_names_missing_and_obsolete_messages(tmp_path):
    _write_tree(
        tmp_path,
        {
            "src/polyx/app.py": 'from polyx.core.i18n import _\n\nlabel = _("New string")\n',
            TEMPLATE_REL: _pot(_entry("Old string", "", location="src/polyx/app.py:1")),
        },
    )

    findings = audit.audit_template(tmp_path)

    assert {finding.kind for finding in findings} == {"stale-template"}
    detail = " ".join(finding.detail for finding in findings)
    assert "New string" in detail
    assert "Old string" in detail
    missing = next(finding for finding in findings if "New string" in finding.detail)
    assert missing.path == "src/polyx/app.py"
    assert missing.line == 3


def test_stale_template_names_location_drift(tmp_path):
    _write_tree(
        tmp_path,
        {
            "src/polyx/app.py": 'from polyx.core.i18n import _\n\n\n\nlabel = _("Open")\n',
            TEMPLATE_REL: _pot(_entry("Open", "", location="src/polyx/app.py:3")),
        },
    )

    findings = audit.audit_template(tmp_path)

    assert len(findings) == 1
    assert findings[0].kind == "stale-template"
    assert "location" in findings[0].detail
    assert "Open" in findings[0].detail


def test_missing_template_is_a_stale_template_finding(tmp_path):
    _write_tree(
        tmp_path, {"src/polyx/app.py": 'from polyx.core.i18n import _\n\nlabel = _("Open")\n'}
    )

    findings = audit.audit_template(tmp_path)

    assert findings
    assert findings[0].kind == "stale-template"
    assert "missing" in findings[0].detail


# ---------------------------------------------------------------------------
# Empty translations.
# ---------------------------------------------------------------------------


def test_empty_translation_fails_the_gate(tmp_path):
    _write_tree(
        tmp_path,
        {
            "src/polyx/app.py": 'from polyx.core.i18n import _\n\nlabel = _("Open")\n',
            TEMPLATE_REL: _pot(_entry("Open", "")),
            CATALOG_REL: _catalog(_entry("Open", "")),
        },
    )

    findings = audit.audit_catalogs(tmp_path)

    assert findings
    assert findings[0].kind == "empty-translation"
    assert findings[0].path == CATALOG_REL
    assert findings[0].line > 0
    assert "Open" in findings[0].detail


def test_translation_missing_from_the_catalog_fails_the_gate(tmp_path):
    _write_tree(
        tmp_path,
        {
            "src/polyx/app.py": 'from polyx.core.i18n import _\n\nlabel = _("Open")\n',
            TEMPLATE_REL: _pot(_entry("Open", "")),
            CATALOG_REL: _catalog(""),
        },
    )

    findings = audit.audit_catalogs(tmp_path)

    assert findings
    assert findings[0].kind == "empty-translation"
    assert "missing" in findings[0].detail
    assert "Open" in findings[0].detail


def test_a_plural_with_one_empty_form_fails_the_gate(tmp_path):
    plural = (
        '#: src/polyx/app.py:3\nmsgid "%(n)d image"\nmsgid_plural "%(n)d images"\n'
        'msgstr[0] "%(n)d imagen"\nmsgstr[1] ""\n\n'
    )
    _write_tree(
        tmp_path,
        {
            "src/polyx/app.py": (
                "from polyx.core.i18n import ngettext\n\n"
                'label = ngettext("%(n)d image", "%(n)d images", 2)\n'
            ),
            TEMPLATE_REL: _pot(plural),
            CATALOG_REL: _catalog(plural),
        },
    )

    findings = audit.audit_catalogs(tmp_path)

    assert findings
    assert findings[0].kind == "empty-translation"
    assert "plural" in findings[0].detail


# ---------------------------------------------------------------------------
# Placeholder mismatch.
# ---------------------------------------------------------------------------


def test_placeholder_mismatch_fails_the_gate(tmp_path):
    _write_tree(
        tmp_path,
        {
            "src/polyx/app.py": (
                'from polyx.core.i18n import _\n\nlabel = _("%(count)d images")\n'
            ),
            TEMPLATE_REL: _pot(_entry("%(count)d images", "")),
            CATALOG_REL: _catalog(_entry("%(count)d images", "%(total)d imágenes")),
        },
    )

    findings = audit.audit_catalogs(tmp_path)

    assert findings
    assert findings[0].kind == "placeholder-mismatch"
    assert "count" in findings[0].detail
    assert "total" in findings[0].detail


def test_a_formatted_placeholder_mismatch_fails_the_gate(tmp_path):
    """The catalog ships ``%(done)6.1f``; dropping it must not pass silently."""
    _write_tree(
        tmp_path,
        {
            "src/polyx/app.py": (
                'from polyx.core.i18n import _\n\nlabel = _("%(done)6.1f of %(total)6.1f MB")\n'
            ),
            TEMPLATE_REL: _pot(_entry("%(done)6.1f of %(total)6.1f MB", "")),
            CATALOG_REL: _catalog(
                _entry("%(done)6.1f of %(total)6.1f MB", "%(hecho)6.1f de %(total)6.1f MB")
            ),
        },
    )

    findings = audit.audit_catalogs(tmp_path)

    assert findings
    assert findings[0].kind == "placeholder-mismatch"
    assert "done" in findings[0].detail
    assert "hecho" in findings[0].detail


def test_a_reordered_formatted_placeholder_passes(tmp_path):
    """Reordering is allowed; only the set of names has to match."""
    _write_tree(
        tmp_path,
        {
            "src/polyx/app.py": (
                'from polyx.core.i18n import _\n\nlabel = _("%(done)6.1f of %(total)6.1f MB")\n'
            ),
            TEMPLATE_REL: _pot(_entry("%(done)6.1f of %(total)6.1f MB", "")),
            CATALOG_REL: _catalog(
                _entry("%(done)6.1f of %(total)6.1f MB", "%(total)6.1f de %(done)6.1f MB")
            ),
        },
    )

    assert audit.audit_catalogs(tmp_path) == []


def test_positional_placeholder_in_a_translation_fails_the_gate(tmp_path):
    _write_tree(
        tmp_path,
        {
            "src/polyx/app.py": (
                'from polyx.core.i18n import _\n\nlabel = _("%(count)d images")\n'
            ),
            TEMPLATE_REL: _pot(_entry("%(count)d images", "")),
            CATALOG_REL: _catalog(_entry("%(count)d images", "%d imágenes")),
        },
    )

    findings = audit.audit_catalogs(tmp_path)

    assert findings
    assert findings[0].kind == "placeholder-mismatch"


def test_braces_in_a_translation_fail_the_gate(tmp_path):
    _write_tree(
        tmp_path,
        {
            "src/polyx/app.py": (
                'from polyx.core.i18n import _\n\nlabel = _("%(count)d images")\n'
            ),
            TEMPLATE_REL: _pot(_entry("%(count)d images", "")),
            CATALOG_REL: _catalog(_entry("%(count)d images", "{count} imágenes")),
        },
    )

    findings = audit.audit_catalogs(tmp_path)

    assert findings
    assert findings[0].kind == "placeholder-mismatch"


def test_a_spanish_placeholder_name_fails_the_gate(tmp_path):
    _write_tree(
        tmp_path,
        {
            "src/polyx/app.py": (
                'from polyx.core.i18n import _\n\nlabel = _("%(modelo)s is ready")\n'
            ),
            TEMPLATE_REL: _pot(_entry("%(modelo)s is ready", "")),
            CATALOG_REL: _catalog(_entry("%(modelo)s is ready", "%(modelo)s listo")),
        },
    )

    findings = audit.audit_catalogs(tmp_path)

    assert findings
    assert findings[0].kind == "placeholder-name"
    assert "modelo" in findings[0].detail


def test_english_placeholder_names_pass(tmp_path):
    _write_tree(
        tmp_path,
        {
            "src/polyx/app.py": (
                'from polyx.core.i18n import _\n\nlabel = _("%(model)s is ready")\n'
            ),
            TEMPLATE_REL: _pot(_entry("%(model)s is ready", "")),
            CATALOG_REL: _catalog(_entry("%(model)s is ready", "%(model)s listo")),
        },
    )

    assert audit.audit_catalogs(tmp_path) == []


def test_po_reader_recognises_a_malformed_placeholder_name():
    """A name Python would reject is still a token the reader must report."""
    assert po.malformed_placeholders("%(nombre de modelo)s listo") == ["%(nombre de modelo)s"]
    assert po.malformed_placeholders("%(1st)s and %(a-b)s") == ["%(1st)s", "%(a-b)s"]
    assert po.malformed_placeholders("%(name)6.1f") == []
    assert po.malformed_placeholders("%(name)s %(name)s") == []


def test_po_reader_leaves_a_percent_that_is_not_a_substitution():
    """``50%(w/w)`` and ``100%%`` name nothing, so they are not placeholders."""
    assert po.malformed_placeholders("50%(w/w) of the mass") == []
    assert po.malformed_placeholders("50%(w/w) samples") == []
    assert po.malformed_placeholders("100%% sure") == []
    assert po.malformed_placeholders("50% (approx.)") == []


def test_po_reader_still_catches_a_malformed_name_with_a_real_width():
    """The prose boundary must not hide a width that makes the token a format."""
    assert po.malformed_placeholders("%(n total) 5d") == ["%(n total) 5d"]
    assert po.malformed_placeholders("%(n total)05d") == ["%(n total)05d"]
    assert po.malformed_placeholders("%(n total).2f") == ["%(n total).2f"]


@pytest.mark.parametrize("conversion", list("diouxXeEfFgGcrsa"))
def test_po_reader_recognises_every_python_conversion(conversion):
    """A malformed name is a defect whatever conversion Python would accept."""
    token = f"%(bad name){conversion}"
    assert po.malformed_placeholders(token) == [token]


def test_an_invalid_placeholder_name_fails_on_both_sides(tmp_path):
    """The regression: a typo shared by message id and translation passed.

    Both sides parse to no placeholder at all, so the sets compared equal and
    the audit reported nothing, yet formatting the string raises ``ValueError``.
    """
    _write_tree(
        tmp_path,
        {
            "src/polyx/app.py": (
                'from polyx.core.i18n import _\n\nlabel = _("%(nombre de modelo)s is ready")\n'
            ),
            TEMPLATE_REL: _pot(_entry("%(nombre de modelo)s is ready", "")),
            CATALOG_REL: _catalog(
                _entry("%(nombre de modelo)s is ready", "%(nombre de modelo)s listo")
            ),
        },
    )

    findings = audit.audit_catalogs(tmp_path)

    assert {finding.kind for finding in findings} == {"invalid-placeholder"}
    labels = {finding.detail.split(" for ")[0] for finding in findings}
    assert labels == {"message id", "translation"}
    assert "%(nombre de modelo)s" in findings[0].detail
    assert all(finding.path.endswith("messages.po") and finding.line for finding in findings)


def test_a_translation_only_invalid_placeholder_points_at_the_msgstr_line(tmp_path):
    """The reader edits the translation, so the finding names its line."""
    catalog = _catalog(_entry("Ready", "%(nombre de modelo)s listo"))
    _write_tree(
        tmp_path,
        {
            "src/polyx/app.py": 'from polyx.core.i18n import _\n\nlabel = _("Ready")\n',
            TEMPLATE_REL: _pot(_entry("Ready", "")),
            CATALOG_REL: catalog,
        },
    )

    findings = audit.audit_catalogs(tmp_path)
    entry = po.parse_po(catalog)[1]

    assert [finding.kind for finding in findings] == ["invalid-placeholder"]
    assert findings[0].detail.startswith("translation for")
    assert findings[0].line == entry.msgstr_lineno
    assert findings[0].line != entry.lineno


def test_an_invalid_placeholder_in_a_plural_message_id_fails_the_gate(tmp_path):
    template = (
        '#: src/polyx/app.py:3\nmsgid "%(n total)d image"\nmsgid_plural "%(n total)d images"\n'
        'msgstr[0] ""\nmsgstr[1] ""\n\n'
    )
    catalog = (
        '#: src/polyx/app.py:3\nmsgid "%(n total)d image"\nmsgid_plural "%(n total)d images"\n'
        'msgstr[0] "%(n total)d imagen"\nmsgstr[1] "%(n total)d imágenes"\n\n'
    )
    _write_tree(
        tmp_path,
        {
            "src/polyx/app.py": (
                "from polyx.core.i18n import ngettext\n\n"
                'label = ngettext("%(n total)d image", "%(n total)d images", 2)\n'
            ),
            TEMPLATE_REL: _pot(template),
            CATALOG_REL: _catalog(catalog),
        },
    )

    findings = audit.audit_catalogs(tmp_path)

    assert findings
    assert {finding.kind for finding in findings} == {"invalid-placeholder"}
    assert {"message id", "plural message id"} <= {
        finding.detail.split(" for ")[0] for finding in findings
    }


def test_a_plural_parenthetical_in_a_message_id_fails_the_gate(tmp_path):
    template = (
        '#: src/polyx/app.py:3\nmsgid "%(n)d image(s)"\nmsgid_plural "%(n)d image(s)"\n'
        'msgstr[0] ""\nmsgstr[1] ""\n\n'
    )
    catalog = (
        '#: src/polyx/app.py:3\nmsgid "%(n)d image(s)"\nmsgid_plural "%(n)d image(s)"\n'
        'msgstr[0] "%(n)d imagen(es)"\nmsgstr[1] "%(n)d imágenes"\n\n'
    )
    _write_tree(
        tmp_path,
        {
            "src/polyx/app.py": (
                "from polyx.core.i18n import ngettext\n\n"
                'label = ngettext("%(n)d image(s)", "%(n)d image(s)", 2)\n'
            ),
            TEMPLATE_REL: _pot(template),
            CATALOG_REL: _catalog(catalog),
        },
    )

    findings = audit.audit_catalogs(tmp_path)

    assert findings
    assert findings[0].kind == "plural-parenthetical"
    assert "ngettext" in findings[0].detail


def test_a_plural_through_ngettext_passes(tmp_path):
    template = (
        '#: src/polyx/app.py:3\nmsgid "%(n)d image"\nmsgid_plural "%(n)d images"\n'
        'msgstr[0] ""\nmsgstr[1] ""\n\n'
    )
    catalog = (
        '#: src/polyx/app.py:3\nmsgid "%(n)d image"\nmsgid_plural "%(n)d images"\n'
        'msgstr[0] "%(n)d imagen"\nmsgstr[1] "%(n)d imágenes"\n\n'
    )
    _write_tree(
        tmp_path,
        {
            "src/polyx/app.py": (
                "from polyx.core.i18n import ngettext\n\n"
                'label = ngettext("%(n)d image", "%(n)d images", 2)\n'
            ),
            TEMPLATE_REL: _pot(template),
            CATALOG_REL: _catalog(catalog),
        },
    )

    assert audit.audit_catalogs(tmp_path) == []


# ---------------------------------------------------------------------------
# Spanish literals that never reach a catalog.
# ---------------------------------------------------------------------------


def test_a_spanish_string_literal_outside_the_catalog_fails_the_gate(tmp_path):
    """A Spanish literal assigned to a variable bypasses the Qt sink scan."""
    _write_tree(
        tmp_path,
        {"src/polyx/gui/page.py": ('def title():\n    return "Año de muestreo"\n')},
    )

    findings = audit.audit_spanish_literals(tmp_path)

    assert findings
    assert findings[0].kind == "spanish-literal"
    assert findings[0].path == "src/polyx/gui/page.py"
    assert findings[0].line == 2
    assert "Año de muestreo" in findings[0].detail


def test_a_docstring_with_spanish_is_not_interface_text(tmp_path):
    _write_tree(
        tmp_path,
        {
            "src/polyx/gui/page.py": (
                'def title():\n    """Devuelve el año."""\n    return "Year"\n'
            )
        },
    )

    assert audit.audit_spanish_literals(tmp_path) == []


def test_the_out_of_scope_sinks_and_data_tokens_are_allowlisted():
    """Logs, citations and internal tokens are explicit, not a directory skip."""
    assert audit.audit_spanish_literals(ROOT) == []


# ---------------------------------------------------------------------------
# Dynamic translation calls.
# ---------------------------------------------------------------------------


def test_fstring_translation_call_fails_the_gate(tmp_path):
    _write_tree(
        tmp_path,
        {
            "src/polyx/gui/page.py": (
                "from polyx.core.i18n import _\n\n\n"
                "def label(name):\n"
                '    return _(f"Hello {name}")\n'
            )
        },
    )

    findings = audit.audit_sources(tmp_path)

    assert findings
    assert findings[0].kind == "dynamic-call"
    assert findings[0].path == "src/polyx/gui/page.py"
    assert findings[0].line == 5
    assert "f-string" in findings[0].detail


def test_positional_brace_translation_call_fails_the_gate(tmp_path):
    _write_tree(
        tmp_path,
        {
            "src/polyx/gui/page.py": (
                "from polyx.core.i18n import _\n\n\n"
                "def label(name):\n"
                '    return _("Hello {}".format(name))\n'
            )
        },
    )

    findings = audit.audit_sources(tmp_path)

    assert findings
    assert findings[0].kind == "dynamic-call"
    assert "format" in findings[0].detail


def test_literal_braces_in_a_translation_call_fail_the_gate(tmp_path):
    _write_tree(
        tmp_path,
        {"src/polyx/gui/page.py": 'from polyx.core.i18n import _\n\nlabel = _("Hello {}")\n'},
    )

    findings = audit.audit_sources(tmp_path)

    assert findings
    assert findings[0].kind == "dynamic-call"
    assert "brace" in findings[0].detail


# ---------------------------------------------------------------------------
# Unwrapped strings that reach a widget.
# ---------------------------------------------------------------------------


def test_unwrapped_widget_string_fails_the_gate(tmp_path):
    _write_tree(
        tmp_path,
        {
            "src/polyx/gui/page.py": (
                "from PySide6.QtWidgets import QLabel\n\n\n"
                "def build():\n"
                '    return QLabel("Open folder")\n'
            )
        },
    )

    findings = audit.audit_sources(tmp_path)

    assert findings
    assert findings[0].kind == "unwrapped-string"
    assert findings[0].path == "src/polyx/gui/page.py"
    assert findings[0].line == 5
    assert "Open folder" in findings[0].detail


def test_a_wrapped_widget_string_passes(tmp_path):
    _write_tree(
        tmp_path,
        {
            "src/polyx/gui/page.py": (
                "from PySide6.QtWidgets import QLabel\n"
                "from polyx.core.i18n import _\n\n\n"
                "def build():\n"
                '    return QLabel(_("Open folder"))\n'
            )
        },
    )

    assert audit.audit_sources(tmp_path) == []


def test_a_message_box_text_is_checked(tmp_path):
    _write_tree(
        tmp_path,
        {
            "src/polyx/gui/page.py": (
                "from PySide6.QtWidgets import QMessageBox\n"
                "from polyx.core.i18n import _\n\n\n"
                "def warn(parent):\n"
                '    QMessageBox.warning(parent, _("Error"), "Could not open the file")\n'
            )
        },
    )

    findings = audit.audit_sources(tmp_path)

    assert findings
    assert findings[0].kind == "unwrapped-string"
    assert "Could not open the file" in findings[0].detail


def test_an_f_string_with_an_unwrapped_tail_is_checked(tmp_path):
    _write_tree(
        tmp_path,
        {
            "src/polyx/gui/page.py": (
                "from PySide6.QtWidgets import QLabel\n"
                "from polyx.core.i18n import _\n\n\n"
                "def build(count):\n"
                "    label = QLabel()\n"
                "    label.setText(f\"{_('Ready')} {count} items\")\n"
                "    return label\n"
            )
        },
    )

    findings = audit.audit_sources(tmp_path)

    assert findings
    assert findings[0].kind == "unwrapped-string"
    assert "items" in findings[0].detail


def test_markup_and_punctuation_are_not_user_visible_text(tmp_path):
    _write_tree(
        tmp_path,
        {
            "src/polyx/gui/page.py": (
                "from PySide6.QtWidgets import QLabel\n\n\n"
                "def build():\n"
                "    label = QLabel()\n"
                '    label.setText("<b>")\n'
                '    label.setText("—")\n'
                "    label.setText(\"<br><span style='font-size:9pt'>\")\n"
                "    return label\n"
            )
        },
    )

    assert audit.audit_sources(tmp_path) == []


def test_stylesheets_and_object_names_are_not_translated(tmp_path):
    _write_tree(
        tmp_path,
        {
            "src/polyx/gui/page.py": (
                "from PySide6.QtWidgets import QLabel\n\n\n"
                "def build():\n"
                "    label = QLabel()\n"
                '    label.setStyleSheet("color: red")\n'
                '    label.setObjectName("main_label")\n'
                "    return label\n"
            )
        },
    )

    assert audit.audit_sources(tmp_path) == []


# ---------------------------------------------------------------------------
# Non-Qt surfaces: the command line and the HTML documents built by hand.
# ---------------------------------------------------------------------------


def test_cli_printed_message_without_translation_fails_the_gate(tmp_path):
    _write_tree(
        tmp_path,
        {
            "src/polyx/cli/tool.py": (
                'from polyx.core.i18n import _\n\n\ndef main():\n    print("Open folder")\n'
            )
        },
    )

    findings = audit.audit_sources(tmp_path)

    assert findings
    assert findings[0].kind == "unwrapped-string"
    assert findings[0].path == "src/polyx/cli/tool.py"
    assert findings[0].line == 5
    assert "Open folder" in findings[0].detail


def test_cli_argument_help_without_translation_fails_the_gate(tmp_path):
    _write_tree(
        tmp_path,
        {
            "src/polyx/cli/tool.py": (
                "from argparse import ArgumentParser\n\n"
                'parser = ArgumentParser(description="Batch detect")\n'
            )
        },
    )

    findings = audit.audit_sources(tmp_path)

    assert findings
    assert findings[0].kind == "unwrapped-string"
    assert "Batch detect" in findings[0].detail


def test_a_wrapped_cli_message_passes(tmp_path):
    _write_tree(
        tmp_path,
        {
            "src/polyx/cli/tool.py": (
                'from polyx.core.i18n import _\n\n\ndef main():\n    print(_("Open folder"))\n'
            )
        },
    )

    assert audit.audit_sources(tmp_path) == []


def test_cli_machine_contract_strings_pass(tmp_path):
    """CSV headers, metadata keys and log messages are not prose."""
    _write_tree(
        tmp_path,
        {
            "src/polyx/cli/tool.py": (
                "import logging\n\n"
                "log = logging.getLogger(__name__)\n\n\n"
                "def write(rows):\n"
                '    header = "image,class,conf"\n'
                '    key = "schema_version"\n'
                '    log.info("run started")\n'
                "    return rows\n"
            )
        },
    )

    assert audit.audit_sources(tmp_path) == []


def test_compact_report_prose_without_translation_fails_the_gate(tmp_path):
    _write_tree(
        tmp_path,
        {
            "src/polyx/core/report_simple.py": (
                'def generate():\n    return "<h1>Poly-X run report</h1>"\n'
            )
        },
    )

    findings = audit.audit_sources(tmp_path)

    assert findings
    assert findings[0].kind == "unwrapped-string"
    assert "Poly-X run report" in findings[0].detail


def test_training_summary_prose_without_translation_fails_the_gate(tmp_path):
    _write_tree(
        tmp_path,
        {
            "src/polyx/gui/trainer/pages/summary.py": (
                'def build():\n    return "<h2>Referencias</h2>"\n'
            )
        },
    )

    findings = audit.audit_sources(tmp_path)

    assert findings
    assert findings[0].kind == "unwrapped-string"
    assert "Referencias" in findings[0].detail


def test_bibliography_citations_are_not_flagged(tmp_path):
    """Citations are names and titles, not interface prose."""
    _write_tree(
        tmp_path,
        {
            "src/polyx/gui/trainer/pages/summary.py": (
                'def build():\n    return "<li>Pérez M (2024). Development of a new method.</li>"\n'
            )
        },
    )

    assert audit.audit_sources(tmp_path) == []


def test_html_machine_contract_strings_pass(tmp_path):
    _write_tree(
        tmp_path,
        {
            "src/polyx/core/report_simple.py": (
                "CSS = '*{box-sizing:border-box;}'\n"
                "HEADER = 'image,class,conf'\n"
                "PATH = 'run.json'\n"
            )
        },
    )

    assert audit.audit_sources(tmp_path) == []


def test_report_html_raw_label_fails_the_gate(tmp_path):
    """The full report builds HTML by hand; a text node is still visible text."""
    _write_tree(
        tmp_path,
        {
            "src/polyx/gui/report/sections.py": (
                "def breadcrumb(station, stretch, plate):\n"
                '    return f"<td>{station} &middot; tramo {stretch}'
                ' &middot; placa {plate}</td>"\n'
            )
        },
    )

    findings = audit.audit_sources(tmp_path)

    assert findings
    assert findings[0].kind == "unwrapped-string"
    assert findings[0].path == "src/polyx/gui/report/sections.py"
    assert findings[0].line == 2
    assert "tramo" in findings[0].detail


def test_report_html_neutral_tokens_are_not_flagged(tmp_path):
    """CSS, metric abbreviations, units and citations are not prose to translate."""
    _write_tree(
        tmp_path,
        {
            "src/polyx/gui/report/sections.py": (
                'STYLE = "<style>.kpi { color: red; }</style>"\n'
                'ROW = "<tr><th>TP</th><th>FP</th><th>FN</th><th>MISCLS</th></tr>"\n'
                'SCALE = "<p>100 mm &divide; 2 px = 50 µm/px</p>"\n'
                'REF = "<li>Pérez M (2024). Development of a new method.</li>"\n'
                'CREDIT = "<footer>© Cristofher Ferrada</footer>"\n'
            )
        },
    )

    assert audit.audit_sources(tmp_path) == []


# ---------------------------------------------------------------------------
# The real tree.
# ---------------------------------------------------------------------------


def test_the_real_tree_passes_the_audit():
    findings = audit.audit_tree(ROOT)

    assert not findings, "\n".join(str(finding) for finding in findings)


# ---------------------------------------------------------------------------
# Pseudo-locale: development only, never a gate, never shipped.
# ---------------------------------------------------------------------------


def test_the_pseudo_locale_is_ignored_by_the_catalog_gate(tmp_path):
    _write_tree(
        tmp_path,
        {
            "src/polyx/app.py": 'from polyx.core.i18n import _\n\nlabel = _("Open")\n',
            TEMPLATE_REL: _pot(_entry("Open", "")),
            CATALOG_REL: _catalog(_entry("Open", "Abrir")),
            "src/polyx/locales/qps_ploc/LC_MESSAGES/messages.po": _catalog(_entry("Open", "")),
        },
    )

    assert audit.audit_catalogs(tmp_path) == []


def test_the_pseudo_locale_cannot_be_committed_or_shipped():
    ignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "src/polyx/locales/qps_ploc/" in ignore

    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    excludes = pyproject["tool"]["hatch"]["build"]["targets"]["wheel"].get("exclude", [])
    assert any("qps_ploc" in pattern for pattern in excludes)
    sdist_excludes = pyproject["tool"]["hatch"]["build"]["targets"]["sdist"].get("exclude", [])
    assert any("qps_ploc" in pattern for pattern in sdist_excludes)


def test_the_pseudo_catalog_mangles_text_and_keeps_placeholders(tmp_path):
    from tools.i18n import pseudo

    _write_tree(tmp_path, {TEMPLATE_REL: _pot(_entry("Open %(name)s", ""))})

    output = pseudo.generate(tmp_path)

    entry = next(item for item in po.parse_po(output.read_text(encoding="utf-8")) if item.msgid)
    assert entry.msgstr != entry.msgid
    assert "%(name)s" in entry.msgstr
    assert "Open" not in entry.msgstr


# ---------------------------------------------------------------------------
# Packaging: compiled catalogs reach the wheel.
# ---------------------------------------------------------------------------


def test_compiled_catalogs_are_in_the_wheel(tmp_path):
    from tools.i18n import packaging

    _write_tree(tmp_path, {CATALOG_REL: _catalog(_entry("Open", "Abrir"))})

    compiled = packaging.compile_catalogs(tmp_path)

    assert compiled
    assert compiled[0].suffix == ".mo"
    assert compiled[0].is_file()
    assert packaging.wheel_catalog_entries(tmp_path)


def test_hatch_declares_the_compiled_catalogs_as_build_artifacts():
    """``*.mo`` is gitignored, so Hatch excludes it unless it is an artifact.

    The hook writes the file, but Hatchling still filters VCS-ignored paths
    out of the wheel.  This pins the declaration that makes the wheel carry
    the catalogs; the real ``uv build --wheel`` proof lives in the PR.
    """
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    targets = pyproject["tool"]["hatch"]["build"]["targets"]

    for target in ("wheel", "sdist"):
        artifacts = targets[target].get("artifacts", [])
        assert any("*.mo" in pattern for pattern in artifacts), (
            f"{target} target must declare compiled catalogs as artifacts: {artifacts}"
        )


def test_the_build_hook_is_wired_into_pyproject():
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    hooks = pyproject["tool"]["hatch"]["build"]["targets"]["wheel"]["hooks"]

    assert hooks["custom"]["path"] == "tools/i18n/hatch_hook.py"


# ---------------------------------------------------------------------------
# Wiring: the local gate and pre-commit run the audit.
# ---------------------------------------------------------------------------


def test_the_local_gate_runs_the_audit():
    import tools.check as gate

    commands = gate._commands(Path("/usr/bin/python"), [], [])

    assert any("check_i18n.py" in part for command in commands for part in command)


def test_pre_commit_runs_the_audit():
    config = yaml.safe_load((ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8"))
    local = next(repo for repo in config["repos"] if repo["repo"] == "local")
    hook = next(item for item in local["hooks"] if item["id"] == "i18n-audit")

    assert hook["entry"] == "python tools/check_i18n.py"
    assert hook["pass_filenames"] is False
    assert hook["language"] == "python"
    assert not hook.get("additional_dependencies")
    pattern = __import__("re").compile(hook["files"])
    assert pattern.search("src/polyx/gui/page.py")
    assert pattern.search(CATALOG_REL)
    assert pattern.search(TEMPLATE_REL)


# ---------------------------------------------------------------------------
# Runtime: a missing catalog is an error, and languages are discovered.
# ---------------------------------------------------------------------------


def test_a_missing_explicit_language_is_logged_and_falls_back(monkeypatch, caplog):
    import polyx.core.i18n as i18n

    monkeypatch.setenv("POLYX_LOCALE", "fr")
    with caplog.at_level("ERROR", logger="polyx.core.i18n"):
        importlib.reload(i18n)

    assert i18n.language() == "en"
    assert "fr" in caplog.text
    monkeypatch.delenv("POLYX_LOCALE", raising=False)
    importlib.reload(i18n)


def test_an_explicit_language_with_an_empty_catalog_directory_is_logged(
    tmp_path, monkeypatch, caplog
):
    """A directory is not a catalog: a chosen language with no file is an error."""
    import polyx.core.i18n as i18n

    previous_language = i18n.language()
    real_locales = i18n.LOCALES_DIR
    (tmp_path / "fr" / "LC_MESSAGES").mkdir(parents=True)
    monkeypatch.setattr(i18n, "LOCALES_DIR", tmp_path)

    with caplog.at_level("ERROR", logger="polyx.core.i18n"):
        assert i18n.set_language("fr") is False

    assert "fr" in caplog.text
    monkeypatch.setattr(i18n, "LOCALES_DIR", real_locales)
    i18n.set_language(previous_language, persist=False)


def test_a_detected_system_language_without_a_catalog_stays_silent(tmp_path, monkeypatch, caplog):
    """The system locale was detected, not chosen: falling back is not an error."""
    import polyx.core.i18n as i18n

    previous_language = i18n.language()
    real_locales = i18n.LOCALES_DIR
    (tmp_path / "fr" / "LC_MESSAGES").mkdir(parents=True)
    monkeypatch.setattr(i18n, "LOCALES_DIR", tmp_path)
    monkeypatch.setattr(i18n, "_detect_system_language", lambda: "fr")
    monkeypatch.delenv("POLYX_LOCALE", raising=False)
    monkeypatch.setattr(i18n.preferences, "get", lambda key: None)

    with caplog.at_level("ERROR", logger="polyx.core.i18n"):
        assert i18n.carry() == "en"

    assert caplog.text == ""
    monkeypatch.setattr(i18n, "LOCALES_DIR", real_locales)
    i18n.set_language(previous_language, persist=False)


def test_available_languages_discovers_a_new_catalog_directory(tmp_path, monkeypatch):
    import polyx.core.i18n as i18n

    (tmp_path / "pt" / "LC_MESSAGES").mkdir(parents=True)
    (tmp_path / "pt" / "LC_MESSAGES" / "messages.po").write_text(
        _catalog(_entry("Open", "Abrir")), encoding="utf-8"
    )
    (tmp_path / "xx" / "LC_MESSAGES").mkdir(parents=True)
    (tmp_path / "xx" / "LC_MESSAGES" / "messages.po").write_text(
        _catalog(_entry("Open", "Abrir")), encoding="utf-8"
    )
    monkeypatch.setattr(i18n, "LOCALES_DIR", tmp_path)

    languages = i18n.available_languages()

    assert "pt" in languages
    assert languages["pt"] != "pt"
    assert languages["xx"] == "xx"


def test_a_fresh_checkout_compiles_a_catalog_on_demand(tmp_path, monkeypatch):
    import polyx.core.i18n as i18n

    previous_language = i18n._language
    previous_catalog = i18n._catalog
    (tmp_path / "es" / "LC_MESSAGES").mkdir(parents=True)
    (tmp_path / "es" / "LC_MESSAGES" / "messages.po").write_text(
        _catalog(_entry("Open", "Abrir")), encoding="utf-8"
    )
    monkeypatch.setattr(i18n, "LOCALES_DIR", tmp_path)

    # Force a real transition: selecting the language that is already active is
    # deliberately a no-op, so it would not read the catalog from ``tmp_path``.
    assert i18n.set_language("en") is True
    assert i18n.set_language("es") is True
    assert i18n._("Open") == "Abrir"
    monkeypatch.setattr(i18n, "_language", previous_language)
    monkeypatch.setattr(i18n, "_catalog", previous_catalog)
