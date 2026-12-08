"""Offline checks for account-owned baselines and legacy catalog discovery."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import launcher


AUTHOR = "owner"
BASE = "upstream/Base"
INSTRUCT = f"{BASE}-Instruct"
MIRROR = f"{AUTHOR}/base-mirror"
TUNED = f"{AUTHOR}/tuned"
STAGE = f"{AUTHOR}/stage"


def model(repo_id, *, tags=(), card=None, private=False, template=True, weights=True, config=True, adapter=False):
    """Supply model metadata and the files used to check whether it can be selected."""
    filenames = [launcher.TEMPLATE_FILE] if template else []
    if weights:
        filenames.append("adapter_model.safetensors" if adapter else "model.safetensors")
    if config:
        filenames.append(launcher.MODEL_CONFIG)
    if adapter:
        filenames.append(launcher.ADAPTER_CONFIG)
    return SimpleNamespace(id=repo_id, tags=tags, card_data=card, private=private, gated=False,
                           siblings=[SimpleNamespace(rfilename=name, size=10) for name in filenames],
                           library_name="peft" if adapter else "transformers", safetensors=None, sha="revision")


class Catalog:
    def __init__(self, owned, upstream):
        self.owned = owned
        self.by_id = {**{info.id: info for info in owned}, **upstream}
        self.lookups = []

    def list_models(self, *, author, full, cardData):
        return self.owned

    def model_info(self, repo_id, **kwargs):
        self.lookups.append(repo_id)
        return self.by_id[repo_id]


class BaselineMenuTest(unittest.TestCase):
    def menu(self, catalog):
        """Exercise the actual model discovery entry point against the small fake catalog."""
        with patch.object(launcher.hub, "api", return_value=catalog), \
             patch.object(launcher.hub, "INCLUDE_PRIVATE", False), \
             patch.object(launcher.PrecisionReads, "trained", return_value=SimpleNamespace(at=None)), \
             patch.object(launcher.tooluse, "verdict", side_effect=lambda *args, **kw: kw.get("lent_from")):
            rows, notes = launcher.list_menu_models(AUTHOR)
        self.assertEqual(notes, [])
        return {row["id"]: row for row in rows}

    def test_mirror_displaces_only_the_matching_checkpoint(self):
        mirror = model(MIRROR, tags=("baseline", "loyalty"), card={"baseline_source": BASE.lower()}, template=False)
        tuned = model(TUNED, card={"base_model": BASE})
        stage = model(STAGE, tags=("baseline",))
        catalog = Catalog([mirror, tuned, stage], {BASE: model(BASE), INSTRUCT: model(INSTRUCT)})
        rows = self.menu(catalog)
        self.assertEqual(set(rows), {MIRROR, INSTRUCT, TUNED, STAGE})
        self.assertEqual(rows[MIRROR]["section"], launcher.BASELINE_SECTION)
        self.assertEqual(rows[STAGE]["section"], launcher.BASELINE_SECTION)
        self.assertNotIn(BASE, catalog.lookups)
        self.assertEqual(rows[MIRROR]["aliases"], (BASE.lower(),))
        self.assertEqual(rows[MIRROR]["tools"], TUNED)

    def test_broken_or_hidden_mirror_preserves_the_external_baseline(self):
        for status in ({"weights": False}, {"config": False}, {"private": True}):
            with self.subTest(status=status):
                mirror = model(MIRROR, tags=("baseline",), card={"baseline_source": BASE}, **status)
                tuned = model(TUNED, card={"base_model": BASE})
                rows = self.menu(Catalog([mirror, tuned], {BASE: model(BASE), INSTRUCT: model(INSTRUCT)}))
                self.assertIn(BASE, rows)
                self.assertIn(INSTRUCT, rows)

    def test_mirror_without_a_usable_template_keeps_upstream_available(self):
        mirror = model(MIRROR, tags=("baseline",), card={"baseline_source": BASE}, template=False)
        tuned = model(TUNED, card={"base_model": BASE}, template=False)
        rows = self.menu(Catalog([mirror, tuned], {BASE: model(BASE), INSTRUCT: model(INSTRUCT)}))
        self.assertTrue(rows[BASE]["runnable"])
        self.assertFalse(rows[MIRROR]["runnable"])
        self.assertIn("no chat template", rows[MIRROR]["kind"])

    def test_adapter_mirror_uses_its_adapter_config(self):
        mirror = model(MIRROR, tags=("baseline",), card={"baseline_source": BASE},
                       adapter=True, config=False, template=False)
        tuned = model(TUNED, card={"base_model": BASE})
        rows = self.menu(Catalog([mirror, tuned], {BASE: model(BASE), INSTRUCT: model(INSTRUCT)}))
        self.assertTrue(rows[MIRROR]["runnable"])
        self.assertNotIn(BASE, rows)

    def test_redirect_alias_for_menu_selection(self):
        mirror = model(MIRROR, tags=("baseline",), card={"baseline_source": BASE}, template=False)
        old_id = "old-owner/Base"
        tuned = model(TUNED, card={"base_model": old_id})
        instruct_id = f"{old_id}-Instruct"
        catalog = Catalog([mirror, tuned], {old_id: model(BASE), instruct_id: model(INSTRUCT)})
        rows = self.menu(catalog)
        self.assertNotIn(BASE, rows)
        self.assertEqual(rows[MIRROR]["aliases"], (BASE, old_id))
        self.assertTrue(rows[MIRROR]["runnable"])
        self.assertEqual(rows[MIRROR]["tools"], TUNED)
        with patch.object(launcher, "AUTHOR", AUTHOR):
            self.assertEqual(launcher.chat_template_donor(catalog, MIRROR, rows[MIRROR]["aliases"]), TUNED)

    def test_template_donor_for_explicitly_named_mirror(self):
        mirror = model(MIRROR, tags=("baseline",), card={"baseline_source": BASE}, template=False)
        tuned = model(TUNED, card={"base_model": BASE})
        with patch.object(launcher, "AUTHOR", AUTHOR):
            self.assertEqual(launcher.chat_template_donor(Catalog([mirror, tuned], {}), MIRROR), TUNED)


if __name__ == "__main__":
    unittest.main()
