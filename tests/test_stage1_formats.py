"""Regression checks for patent body formats accepted by Stage 1."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from dianshi_rxndb.processors.text.patent_parser import find_patent_source, process_patent_file


class Stage1FormatTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "PATENT"
        self.root.mkdir()
        self.output = Path(self.temp.name) / "stage1"
        self.output.mkdir()

    def extract(self, filename, content):
        source = self.root / filename
        source.write_text(content, encoding="utf-8")
        with contextlib.redirect_stdout(io.StringIO()):
            result = process_patent_file(source, self.output)
        self.assertIsNotNone(result)
        return json.loads(result.read_text(encoding="utf-8"))

    def test_uspto_txt_reads_detailed_description_only(self):
        data = self.extract(
            "PATENT.txt",
            "PATN\nTTL  Metadata\nBSUM\nPAC  Background\n"
            "DETD\nPAC  Example 1\nPAR  Mix compound A with compound B\n"
            "      and heat the mixture.\nPAC  Product A\nPAR  Isolate the product.\n"
            "CLMS\nPAC  Claim heading\nPAR  Claim text.\n",
        )
        self.assertEqual([item["title"] for item in data], ["Example 1"])
        text = str(data[0]["content"])
        body = " ".join(part for item in data[0]["content"] for part in item.get("content", []))
        self.assertIn("Mix compound A with compound B and heat the mixture.", body)
        self.assertIn("Product A", text)
        self.assertNotIn("Claim text", text)
        self.assertNotIn("Metadata", text)

    def test_sgm_ignores_tables_and_uses_description(self):
        data = self.extract(
            "PATENT.SGM",
            '<!DOCTYPE PATDOC SYSTEM "missing.dtd">'
            '<PATDOC><BRFSUM><H>Background</H></BRFSUM>'
            '<DETDESC><H>Example 1</H>'
            '<PARA>Mix A with B.</PARA>'
            '<TABLE><PARA>Table only</PARA></TABLE>'
            '<PARA>Obtain product C.</PARA></DETDESC>'
            '<CLMS><PARA>Claim text.</PARA></CLMS></PATDOC>',
        )
        self.assertEqual([item["title"] for item in data], ["Example 1"])
        text = str(data[0]["content"])
        self.assertIn("Mix A with B.", text)
        self.assertIn("Obtain product C.", text)
        self.assertNotIn("Table only", text)
        self.assertNotIn("Claim text", text)

    def test_xml_with_undefined_dtd_entity_uses_body_fallback(self):
        data = self.extract(
            "PATENT.XML",
            '<?xml version="1.0"?><!DOCTYPE PATDOC SYSTEM "missing.dtd">'
            '<PATDOC><DETDESC><H>Example 1</H>'
            '<PARA>Mix A &ldquo;slowly&rdquo; with B.</PARA>'
            '</DETDESC></PATDOC>',
        )
        self.assertEqual(data[0]["title"], "Example 1")
        self.assertIn("Mix A", str(data[0]["content"]))

    def test_application_xml_uses_subdoc_description(self):
        data = self.extract(
            "PATENT.XML",
            '<?xml version="1.0"?><!DOCTYPE patent-application-publication SYSTEM "missing.dtd">'
            '<patent-application-publication><subdoc-abstract>'
            '<paragraph>Abstract text.</paragraph></subdoc-abstract>'
            '<subdoc-description><section><heading>Example 1</heading>'
            '<paragraph>Mix &lsqb;A&rsqb; with B.</paragraph>'
            '</section></subdoc-description></patent-application-publication>',
        )
        self.assertEqual(data[0]["title"], "Example 1")
        text = str(data[0]["content"])
        self.assertIn("Mix", text)
        self.assertNotIn("Abstract text", text)

    def test_source_prefers_main_sgm_over_auxiliary_txt(self):
        (self.root / "PATENT-C00001.txt").write_text("auxiliary", encoding="utf-8")
        main = self.root / "PATENT.SGM"
        main.write_text("<DETDESC></DETDESC>", encoding="utf-8")
        self.assertEqual(find_patent_source(self.root), main)


if __name__ == "__main__":
    unittest.main()
