// Parse (never execute) the DefiLlama emissions adapter files into a compact JSON syntax tree, so that a Python
// evaluator restricted to arithmetic and the documented schedule helpers can read their vesting schedules.
// Usage: node tools/ts_ast_dump.js <protocols_dir> <out.jsonl>   (called by python -m cqs.data.unlocks build)
// Needs the TypeScript compiler package (global install, or TYPESCRIPT_PATH pointing at it). Round 21.
"use strict";
const fs = require("fs");
const path = require("path");
function loadTs() {
  const tries = [process.env.TYPESCRIPT_PATH, "typescript", "/opt/node22/lib/node_modules/typescript"].filter(Boolean);
  for (const t of tries) {
    try { return require(t); } catch (e) { /* next */ }
  }
  throw new Error("TypeScript compiler not found; set TYPESCRIPT_PATH");
}
const ts = loadTs();

const K = ts.SyntaxKind;
const kind = (n) => K[n.kind];

function conv(n) {
  if (!n) return null;
  switch (n.kind) {
    case K.NumericLiteral: return { k: "num", t: n.text };
    case K.BigIntLiteral: return { k: "num", t: n.text.replace(/n$/, "") };
    case K.StringLiteral:
    case K.NoSubstitutionTemplateLiteral: return { k: "str", t: n.text };
    case K.TemplateExpression:
      return { k: "tpl", head: n.head.text, spans: n.templateSpans.map((s) => ({ e: conv(s.expression), lit: s.literal.text })) };
    case K.Identifier: return { k: "id", t: n.text };
    case K.TrueKeyword: return { k: "bool", t: true };
    case K.FalseKeyword: return { k: "bool", t: false };
    case K.NullKeyword: return { k: "null" };
    case K.PropertyAccessExpression: return { k: "prop", e: conv(n.expression), name: n.name.text };
    case K.ElementAccessExpression: return { k: "elem", e: conv(n.expression), i: conv(n.argumentExpression) };
    case K.CallExpression: return { k: "call", e: conv(n.expression), args: n.arguments.map(conv) };
    case K.NewExpression: return { k: "new", e: conv(n.expression), args: (n.arguments || []).map(conv) };
    case K.BinaryExpression: return { k: "bin", op: K[n.operatorToken.kind], l: conv(n.left), r: conv(n.right) };
    case K.PrefixUnaryExpression: return { k: "pre", op: K[n.operator], e: conv(n.operand) };
    case K.ParenthesizedExpression:
    case K.AsExpression:
    case K.TypeAssertionExpression:
    case K.SatisfiesExpression:
    case K.NonNullExpression: return conv(n.expression);
    case K.ConditionalExpression: return { k: "cond", c: conv(n.condition), a: conv(n.whenTrue), b: conv(n.whenFalse) };
    case K.ArrayLiteralExpression: return { k: "arr", el: n.elements.map(conv) };
    case K.SpreadElement: return { k: "spread", e: conv(n.expression) };
    case K.ObjectLiteralExpression:
      return { k: "obj", props: n.properties.map((p) => {
        if (p.kind === K.PropertyAssignment) return { k: "pa", name: pname(p.name), v: conv(p.initializer) };
        if (p.kind === K.ShorthandPropertyAssignment) return { k: "pa", name: p.name.text, v: { k: "id", t: p.name.text } };
        if (p.kind === K.SpreadAssignment) return { k: "spread", e: conv(p.expression) };
        return { k: "opaque", what: kind(p), name: p.name && pname(p.name) };
      }) };
    case K.ArrowFunction:
    case K.FunctionExpression: {
      // Keep only a body that is one expression (concise arrow) or a block holding a single return statement.
      const params = n.parameters.map((q) => (q.name && q.name.kind === K.Identifier ? q.name.text : null));
      const b = n.body;
      if (b && b.kind !== K.Block) return { k: "fn", params, body: conv(b) };
      if (b && b.statements.length === 1 && b.statements[0].kind === K.ReturnStatement)
        return { k: "fn", params, body: conv(b.statements[0].expression) };
      return { k: "fn", params, body: null };
    }
    default: return { k: "opaque", what: kind(n) };
  }
}

function pname(n) {
  if (!n) return null;
  if (n.kind === K.Identifier || n.kind === K.StringLiteral || n.kind === K.NumericLiteral ||
      n.kind === K.NoSubstitutionTemplateLiteral) return n.text;
  if (n.kind === K.ComputedPropertyName) return { computed: conv(n.expression) };
  return null;
}

function statements(sf) {
  const out = [];
  for (const s of sf.statements) {
    if (s.kind === K.VariableStatement) {
      for (const d of s.declarationList.declarations) {
        if (d.name.kind === K.Identifier) out.push({ k: "const", name: d.name.text, v: conv(d.initializer) });
        else out.push({ k: "opaque", what: "destructuring" });
      }
    } else if (s.kind === K.ExportAssignment) {
      out.push({ k: "export", v: conv(s.expression) });
    } else if (s.kind === K.FunctionDeclaration) {
      out.push({ k: "function", name: s.name ? s.name.text : null });
    } else if (s.kind === K.ImportDeclaration) {
      const names = [];
      const c = s.importClause;
      if (c && c.name) names.push(c.name.text);
      if (c && c.namedBindings && c.namedBindings.elements) for (const e of c.namedBindings.elements) names.push(e.name.text);
      out.push({ k: "import", from: s.moduleSpecifier.text, names });
    } else {
      out.push({ k: "opaque", what: kind(s) });
    }
  }
  return out;
}

const dir = process.argv[2];
const outFile = process.argv[3];
const files = fs.readdirSync(dir).filter((f) => f.endsWith(".ts")).sort();
const lines = files.map((f) => {
  const text = fs.readFileSync(path.join(dir, f), "utf8");
  const sf = ts.createSourceFile(f, text, ts.ScriptTarget.ES2020, false, ts.ScriptKind.TS);
  return JSON.stringify({ file: path.basename(f, ".ts"), stmts: statements(sf) });
});
fs.writeFileSync(outFile, lines.join("\n") + "\n");
console.log("parsed", files.length);
