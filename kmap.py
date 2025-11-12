import os
import platform
import subprocess
import time
from datetime import datetime
from itertools import product
from collections import defaultdict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import networkx as nx
from sympy import symbols, simplify_logic, sympify, And, Or, Not
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib import colors
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader

# ----------------------
# File names (short & clear)
# ----------------------
KMAP_IMG = "kmap_visual.png"
CIRCUIT_BEFORE_IMG = "circuit_before.png"
CIRCUIT_AFTER_IMG = "circuit_after.png"
PDF_REPORT = "kmap_report.pdf"

# ----------------------
# Constants & colors
# ----------------------
VAR_ORDER_4 = ['A', 'B', 'C', 'D']
GRAY_2 = [0, 1, 3, 2]  # Gray order mapping for 2-bit groups: 00,01,11,10
GROUP_COLORS = ['#FF9999', '#99CCFF', '#99FF99', '#FFD580', '#C299FF', '#FFB3E6', '#B3E6FF', '#FF6666']

# ----------------------
# K-map helpers
# ----------------------
def kmap_coords_4vars(m):
    a = (m >> 3) & 1
    b = (m >> 2) & 1
    c = (m >> 1) & 1
    d = m & 1
    ab = (a << 1) | b
    cd = (c << 1) | d
    row = GRAY_2.index(ab)
    col = GRAY_2.index(cd)
    return row, col

def build_kmap(expr_sym):
    """Return 4x4 numpy array for expression evaluated at all minterms 0..15."""
    k = np.zeros((4,4), dtype=int)
    for m in range(16):
        r, c = kmap_coords_4vars(m)
        subs = {'A': (m >> 3) & 1, 'B': (m >> 2) & 1, 'C': (m >> 1) & 1, 'D': m & 1}
        try:
            val = int(bool(expr_sym.subs({symbols(k): v for k, v in subs.items()})))
        except Exception:
            # fallback evaluation
            val = int(bool(sympify(str(expr_sym)).subs({symbols(k): v for k, v in subs.items()})))
        k[r, c] = val
    return k

def cells_in_rect(r0, h, c0, w):
    s = set()
    for dr in range(h):
        for dc in range(w):
            r = (r0 + dr) % 4
            c = (c0 + dc) % 4
            s.add((r, c))
    return s

def generate_candidates(kmap):
    """Generate candidate groups (octets, quads, pairs, singles) as frozenset of coordinates."""
    dim_options = {
        8: [(2,4), (4,2)],
        4: [(1,4), (2,2), (4,1)],
        2: [(1,2), (2,1)],
        1: [(1,1)]
    }
    candidates = []
    for size in (8, 4, 2, 1):
        for (h, w) in dim_options[size]:
            for r0 in range(4):
                for c0 in range(4):
                    cells = cells_in_rect(r0, h, c0, w)
                    if all(kmap[r, c] == 1 for (r, c) in cells):
                        candidates.append(frozenset(cells))
    # unique preserve order
    unique = []
    seen = set()
    for c in candidates:
        if c not in seen:
            unique.append(c)
            seen.add(c)
    return unique

def select_groups(kmap):
    """Select a cover from candidates ensuring all ones are covered with preference for large groups."""
    ones = [(r, c) for r in range(4) for c in range(4) if kmap[r, c] == 1]
    if not ones:
        return []
    candidates = generate_candidates(kmap)
    # covering map
    covering = {cell: [g for g in candidates if cell in g] for cell in ones}
    selected_groups = []
    covered = set()
    # essential prime implicants
    for cell in ones:
        groups = covering[cell]
        if len(groups) == 1:
            g = groups[0]
            if g not in selected_groups:
                selected_groups.append(g)
                covered |= set(g)
    remaining = set(ones) - covered
    candidates_sorted = sorted(candidates, key=lambda g: (-len(g)))
    while remaining:
        best = None
        best_cover = set()
        for g in candidates_sorted:
            cov = set(g) & remaining
            if len(cov) > len(best_cover):
                best = g
                best_cover = cov
        if best is None or len(best_cover) == 0:
            # if nothing helps, cover leftover single ones
            for cell in list(remaining):
                selected_groups.append(frozenset([cell]))
                covered.add(cell)
                remaining.remove(cell)
            break
        selected_groups.append(best)
        covered |= set(best)
        remaining = set(ones) - covered
    # dedupe preserve order
    uniq = []
    seen = set()
    for g in selected_groups:
        if g not in seen:
            uniq.append(g)
            seen.add(g)
    return uniq

def group_cells_to_term(cells):
    """Convert a group (set of (r,c)) to a product term string like 'A & ~B & C' (for A,B,C,D)."""
    assigns = []
    for (r, c) in cells:
        ab = GRAY_2[r]
        cd = GRAY_2[c]
        a, b = (ab >> 1) & 1, ab & 1
        cc, dd = (cd >> 1) & 1, cd & 1
        assigns.append((a, b, cc, dd))
    varvals = {}
    for i, var in enumerate(VAR_ORDER_4):
        vals = set(assign[i] for assign in assigns)
        if len(vals) == 1:
            varvals[var] = vals.pop()
    if not varvals:
        return "1"
    parts = []
    for v in VAR_ORDER_4:
        if v in varvals:
            parts.append(v if varvals[v] == 1 else f"~{v}")
    return " & ".join(parts)

# ----------------------
# Gate network builder + layout + drawing
# ----------------------
class GateNode:
    _id_counter = 0
    def __init__(self, kind, label=None):
        self.kind = kind  # 'IN','AND','OR','NOT','CONST'
        self.label = label if label is not None else kind
        self.id = GateNode._id_counter
        GateNode._id_counter += 1
        self.inputs = []  # list of GateNode

def build_gate_network(expr_sym):
    GateNode._id_counter = 0
    nodes = []
    input_cache = {}
    def walk(node):
        from sympy import Symbol
        if node.is_Symbol:
            name = str(node)
            if name not in input_cache:
                n = GateNode('IN', name)
                input_cache[name] = n
                nodes.append(n)
            return input_cache[name]
        if isinstance(node, Not):
            child = walk(node.args[0])
            n = GateNode('NOT')
            n.inputs.append(child)
            nodes.append(n)
            return n
        if isinstance(node, And):
            child_nodes = [walk(a) for a in node.args]
            n = GateNode('AND')
            n.inputs.extend(child_nodes)
            nodes.append(n)
            return n
        if isinstance(node, Or):
            child_nodes = [walk(a) for a in node.args]
            n = GateNode('OR')
            n.inputs.extend(child_nodes)
            nodes.append(n)
            return n
        s = str(node)
        if s in ('True', 'False'):
            n = GateNode('CONST', s)
            nodes.append(n)
            return n
        # fallback
        n = GateNode('IN', s)
        nodes.append(n)
        return n
    out = walk(expr_sym)
    all_nodes = {n.id: n for n in nodes}
    return out, all_nodes

def count_gates_sympy(expr_sym):
    cnt = {'AND': 0, 'OR': 0, 'NOT': 0, 'IN': 0}
    def rec(n):
        if n.is_Symbol:
            cnt['IN'] += 1
            return
        if isinstance(n, Not):
            cnt['NOT'] += 1
            rec(n.args[0]); return
        if isinstance(n, And):
            cnt['AND'] += 1
            for a in n.args: rec(a)
            return
        if isinstance(n, Or):
            cnt['OR'] += 1
            for a in n.args: rec(a)
            return
        try:
            for a in n.args: rec(a)
        except Exception:
            pass
    rec(expr_sym)
    return cnt

def layout_hierarchical(output_node, all_nodes):
    G = nx.DiGraph()
    for n in all_nodes.values():
        G.add_node(n.id, obj=n)
    for n in all_nodes.values():
        for src in n.inputs:
            G.add_edge(src.id, n.id)
    # compute depth
    depth = {nid: 0 for nid in G.nodes()}
    for nid in nx.topological_sort(G):
        for suc in G.successors(nid):
            depth[suc] = max(depth[suc], depth[nid] + 1)
    levels = defaultdict(list)
    for nid, d in depth.items():
        levels[d].append(nid)
    positions = {}
    for lvl, nodes in levels.items():
        for i, nid in enumerate(sorted(nodes)):
            x = lvl
            y = i - (len(nodes)-1)/2
            positions[nid] = (x, y)
    return positions, G

def draw_circuit(output_node, all_nodes, title, savepath):
    positions, G = layout_hierarchical(output_node, all_nodes)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.set_title(title, fontsize=12, pad=12)
    ax.axis('off')
    node_centers = {}
    for nid, node in all_nodes.items():
        x, y = positions[nid]
        px = x * 2.8 + 1.0
        py = y * 1.2 + 0.6
        node_centers[nid] = (px, py)
        if node.kind == 'IN':
            rect = patches.FancyBboxPatch((px-0.26, py-0.14), 0.52, 0.28, boxstyle="round,pad=0.02", edgecolor='black', facecolor='#fafafa')
            ax.add_patch(rect)
            ax.text(px, py, node.label, ha='center', va='center', fontsize=9)
        elif node.kind == 'NOT':
            circ = patches.Circle((px, py), 0.18, edgecolor='black', facecolor='#fff')
            ax.add_patch(circ)
            ax.text(px, py, 'NOT', ha='center', va='center', fontsize=8)
        elif node.kind == 'AND':
            rect = patches.FancyBboxPatch((px-0.42, py-0.2), 0.84, 0.4, boxstyle="round,pad=0.12", edgecolor='black', facecolor='#ffe9d6')
            ax.add_patch(rect)
            ax.text(px, py, 'AND', ha='center', va='center', fontsize=9)
        elif node.kind == 'OR':
            rect = patches.FancyBboxPatch((px-0.42, py-0.2), 0.84, 0.4, boxstyle="round,pad=0.12", edgecolor='black', facecolor='#e7f7ea')
            ax.add_patch(rect)
            ax.text(px, py, 'OR', ha='center', va='center', fontsize=9)
        elif node.kind == 'CONST':
            rect = patches.Rectangle((px-0.28, py-0.12), 0.56, 0.24, edgecolor='black', facecolor='#efefef')
            ax.add_patch(rect)
            ax.text(px, py, node.label, ha='center', va='center', fontsize=9)
        else:
            rect = patches.Rectangle((px-0.34, py-0.18), 0.68, 0.36, edgecolor='black', facecolor='#fff')
            ax.add_patch(rect)
            ax.text(px, py, node.label, ha='center', va='center', fontsize=9)
    # draw wires
    for s, d in G.edges():
        x1, y1 = node_centers[s]
        x2, y2 = node_centers[d]
        mx = (x1 + x2) / 2
        ax.plot([x1, mx, mx, x2], [y1, y1, y2, y2], color='#333', linewidth=1.1, zorder=0)
        ax.plot(x2, y2, marker='o', markersize=3, color='#333')
    # output label at right
    if node_centers:
        maxx = max(cx for cx,cy in node_centers.values())
    else:
        maxx = 1.0
    ax.text(maxx + 1.2, 0.6, "OUTPUT", fontsize=10, fontweight='bold')
    ys = [cy for cx, cy in node_centers.values()] or [0]
    ax.set_xlim(-0.5, maxx + 2.4)
    ax.set_ylim(min(ys)-1, max(ys)+1)
    plt.tight_layout()
    fig.savefig(savepath, dpi=220, bbox_inches='tight')
    plt.close(fig)

# ----------------------
# PDF builder (modern minimal), includes dynamic paragraph describing gate reduction
# ----------------------
def build_pdf_report(user_name, expr_orig, expr_simpl, df_truth, kmap_path, before_path, after_path, counts_before, counts_after, group_terms):
    c = canvas.Canvas(PDF_REPORT, pagesize=A4)
    w, h = A4
    margin = 28 * mm
    y = h - margin

    # Header
    c.setFont("Helvetica-Bold", 18)
    c.setFillColor(colors.HexColor("#2F5061"))
    c.drawString(margin, y, "K-Map Simplifier & Logic Visualizer")
    y -= 10 * mm

    c.setFont("Helvetica", 10)
    c.setFillColor(colors.black)
    c.drawString(margin, y, f"Prepared by: {user_name}")
    c.drawString(margin + 100 * mm, y, f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    y -= 6 * mm
    c.drawString(margin, y, "Course: Computational Structures    |    Teacher: Satyajit Das    |    Institution: VIT Vellore")
    y -= 10 * mm

    # Expressions
    c.setFont("Helvetica-Bold", 12)
    c.setFillColor(colors.HexColor("#2F5061"))
    c.drawString(margin, y, "Boolean Expressions")
    y -= 6 * mm
    c.setFont("Helvetica", 10)
    c.setFillColor(colors.black)
    c.drawString(margin, y, "Original:")
    c.drawString(margin + 30 * mm, y, str(expr_orig))
    y -= 5 * mm
    c.drawString(margin, y, "Simplified:")
    c.drawString(margin + 30 * mm, y, str(expr_simpl))
    y -= 10 * mm

    # Truth table
    c.setFont("Helvetica-Bold", 12)
    c.setFillColor(colors.HexColor("#2F5061"))
    c.drawString(margin, y, "Truth Table")
    y -= 6 * mm
    c.setFont("Courier", 8)
    table_text = df_truth.to_string(index=False)
    for line in table_text.split('\n'):
        if y < margin + 40 * mm:
            c.showPage(); y = h - margin
        c.drawString(margin, y, line)
        y -= 4.6 * mm
    y -= 6 * mm

    # K-map image
    if os.path.exists(kmap_path):
        if y < 90 * mm:
            c.showPage(); y = h - margin
        c.setFont("Helvetica-Bold", 12)
        c.setFillColor(colors.HexColor("#2F5061"))
        c.drawString(margin, y, "K-map (4×4) — highlighted groups")
        y -= 6 * mm
        img = ImageReader(kmap_path)
        img_w = w - 2 * margin
        img_h = img_w * 0.62
        c.drawImage(img, margin, y - img_h, width=img_w, height=img_h)
        y -= img_h + 8 * mm

    # Group terms
    c.setFont("Helvetica-Bold", 11)
    c.setFillColor(colors.HexColor("#2F5061"))
    c.drawString(margin, y, "Derived terms from K-map groups")
    y -= 6 * mm
    c.setFont("Helvetica", 10)
    c.setFillColor(colors.black)
    for i, t in enumerate(group_terms):
        if y < margin + 30 * mm:
            c.showPage(); y = h - margin
        c.drawString(margin + 4 * mm, y, f"G{i+1}: {t}")
        y -= 5 * mm
    y -= 8 * mm

    # Circuit images
    for img_path, label in [(before_path, "Circuit — Original Expression"), (after_path, "Circuit — Simplified Expression")]:
        if os.path.exists(img_path):
            if y < 90 * mm:
                c.showPage(); y = h - margin
            c.setFont("Helvetica-Bold", 12)
            c.setFillColor(colors.HexColor("#2F5061"))
            c.drawString(margin, y, label)
            y -= 6 * mm
            img = ImageReader(img_path)
            img_w = w - 2 * margin
            img_h = img_w * 0.36
            c.drawImage(img, margin, y - img_h, width=img_w, height=img_h)
            y -= img_h + 8 * mm

    # Dynamic explanation paragraph
    and_diff = counts_before['AND'] - counts_after['AND']
    or_diff = counts_before['OR'] - counts_after['OR']
    not_diff = counts_before['NOT'] - counts_after['NOT']
    gates_saved = max(and_diff,0) + max(or_diff,0) + max(not_diff,0)
    paragraph = (
        f"The program analyzed the Boolean expression and generated the corresponding logic circuit. "
        f"In the original design, {counts_before['AND']} AND, {counts_before['OR']} OR, and {counts_before['NOT']} NOT gates "
        f"were required. After K-Map simplification, this reduced to {counts_after['AND']} AND, {counts_after['OR']} OR, "
        f"and {counts_after['NOT']} NOT gates, saving {gates_saved} gates overall. This reduction arises because the K-Map groups "
        f"adjacent ones (pairs, quads, octets), which removes redundant product terms — resulting in fewer gates and a simpler circuit."
    )

    c.showPage()
    c.setFont("Helvetica-Bold", 14)
    c.setFillColor(colors.HexColor("#2F5061"))
    c.drawString(margin, h - margin, "Simplification Explanation")
    y2 = h - margin - 12 * mm
    c.setFont("Helvetica", 10)
    c.setFillColor(colors.black)
    for chunk in paragraph.split('. '):
        if y2 < margin + 30 * mm:
            c.showPage(); y2 = h - margin
        c.drawString(margin, y2, chunk.strip() + ('.' if not chunk.endswith('.') else ''))
        y2 -= 6 * mm

    c.save()

    # Auto-open PDF after generation
    try:
        if platform.system() == "Windows":
            os.startfile(PDF_REPORT)
        elif platform.system() == "Darwin":
            subprocess.run(["open", PDF_REPORT])
        else:
            subprocess.run(["xdg-open", PDF_REPORT])
    except Exception:
        print("PDF generated but failed to auto-open. File:", PDF_REPORT)

# ----------------------
# Main program
# ----------------------
def main():
    print("K-Map Simplifier & Logic Visualizer")
    print("Enter Boolean expression using A,B,C,D and operators &, |, ~ (example: (A & ~B) | (C & D))")
    expr_in = input("Expression: ").strip()
    if not expr_in:
        print("No expression entered — exiting.")
        return

    # parse
    try:
        expr_sym = sympify(expr_in, evaluate=True)
    except Exception as e:
        print("Failed to parse expression:", e)
        try:
            expr_sym = sympify(expr_in.replace('~', 'Not('))
        except Exception as e2:
            print("Still failed to parse. Exiting.")
            return

    # simplify (DNF approximates K-map minimization for <=4 vars)
    try:
        expr_simpl = simplify_logic(expr_sym, form='dnf')
    except Exception:
        expr_simpl = expr_sym

    print("\nOriginal expression:", expr_sym)
    print("Simplified expression (DNF):", expr_simpl)

    # truth table for A,B,C,D (16 combinations)
    rows = []
    for vals in product([0, 1], repeat=4):
        subs = {symbols(VAR_ORDER_4[i]): vals[i] for i in range(4)}
        out = int(bool(expr_simpl.subs(subs)))
        rows.append(list(vals) + [out])
    df = pd.DataFrame(rows, columns=VAR_ORDER_4 + ['Output'])
    pd.set_option('display.width', None)
    print("\nTruth table (A B C D | Output):")
    print(df.to_string(index=False))

    # K-map and grouping
    kmap = build_kmap(expr_simpl)
    groups = select_groups(kmap)
    group_terms = [group_cells_to_term(g) for g in groups]
    print("\nDetected groups:")
    for i, t in enumerate(group_terms, start=1):
        print(f"G{i}: {t}")

    # draw grouped K-map (translucent rectangles, group labels)
    figk, axk = plt.subplots(figsize=(6, 6))
    axk.imshow(kmap, cmap='Blues', vmin=0, vmax=1, extent=[0, 4, 0, 4])
    for x in range(1, 4): axk.axvline(x, color='black', linewidth=2)
    for y in range(1, 4): axk.axhline(y, color='black', linewidth=2)
    for r in range(4):
        for c in range(4):
            axk.text(c+0.5, r+0.5, str(kmap[r, c]), ha='center', va='center', fontsize=14, fontweight='bold', color='black')

    # improved grouping visualization (handle wrap-around)
    for idx, g in enumerate(groups):
        col = GROUP_COLORS[idx % len(GROUP_COLORS)]
        rs = sorted([r for r, _ in g])
        cs = sorted([c for _, c in g])
        # compute bounding rectangle accounting for wrap-around by checking ranges
        # If group covers all rows or columns, we set full span
        # For more complex wrap (e.g., corners), simplest visual is to draw smallest axis-aligned bbox,
        # which is acceptable for clarity. We also mark label near min corner.
        r0, r1 = min(rs), max(rs)
        c0, c1 = min(cs), max(cs)
        height = r1 - r0 + 1
        width = c1 - c0 + 1
        # Special-case full wrap-around over rows or cols
        if len(set(rs)) == 4:
            r0, height = 0, 4
        if len(set(cs)) == 4:
            c0, width = 0, 4
        rect = patches.Rectangle((c0, r0), width, height, linewidth=3, edgecolor=col, facecolor=col, alpha=0.25)
        axk.add_patch(rect)
        axk.text(c0 + 0.15, r0 + 0.2, f"G{idx+1}", color=col, fontsize=10, fontweight='bold')

    axk.set_xticks([0.5, 1.5, 2.5, 3.5])
    axk.set_xticklabels(['00', '01', '11', '10'])
    axk.set_yticks([0.5, 1.5, 2.5, 3.5])
    axk.set_yticklabels(['00', '01', '11', '10'])
    axk.set_title("4×4 K-map (AB rows / CD cols) — grouped 1s", fontsize=12, fontweight='bold')
    axk.invert_yaxis()
    plt.tight_layout()
    figk.savefig(KMAP_IMG, dpi=220, bbox_inches='tight')
    plt.show(block=False)

    # build circuits and save images
    out_before, nodes_before = build_gate_network(expr_sym)
    out_after, nodes_after = build_gate_network(expr_simpl)
    draw_circuit(out_before, nodes_before, "Circuit — Original Expression", CIRCUIT_BEFORE_IMG)
    draw_circuit(out_after, nodes_after, "Circuit — Simplified Expression", CIRCUIT_AFTER_IMG)

    # gate counts
    counts_before = count_gates_sympy(expr_sym)
    counts_after = count_gates_sympy(expr_simpl)
    print("\nGate counts (estimated):")
    print("Before:", counts_before)
    print("After :", counts_after)

    # ask to generate PDF
    gen = input("\nGenerate PDF report? (Y/N): ").strip().lower()
    if gen != 'y':
        print("Skipped PDF generation. Images saved:")
        print(" -", KMAP_IMG)
        print(" -", CIRCUIT_BEFORE_IMG)
        print(" -", CIRCUIT_AFTER_IMG)
        return

    name = input("Enter your name (for report): ").strip() or "Anonymous"
    print("Generating PDF report (this may take 1-2 seconds)...")
    build_pdf_report(name, expr_sym, expr_simpl, df, KMAP_IMG, CIRCUIT_BEFORE_IMG, CIRCUIT_AFTER_IMG, counts_before, counts_after, group_terms)
    print("PDF generated and (should be) opened:", PDF_REPORT)

if __name__ == "__main__":
    main()


