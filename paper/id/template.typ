// ---------------------------------------------------------------------------
// Two-column layout modelled on Springer journal articles (A4, Times, 2 cols).
// ---------------------------------------------------------------------------

#let paper(
  title: [],
  authors: (),
  abstract: [],
  keywords: (),
  appendix-body: none,
  body,
) = {
  set page(
    paper: "a4",
    margin: (x: 1.85cm, y: 2.1cm),
    numbering: "1",
    number-align: center,
  )

  set text(
    font: ("Times New Roman", "Libertinus Serif"),
    size: 9.4pt,
    lang: "id",
    hyphenate: true,
  )

  set par(
    justify: true,
    leading: 0.58em,
    spacing: 0.82em,
    first-line-indent: (amount: 1.1em, all: false),
  )

  set heading(numbering: "1.1")
  show heading.where(level: 1): it => block(above: 1.15em, below: 0.55em)[
    #set text(size: 10.6pt, weight: "bold")
    #it
  ]
  show heading.where(level: 2): it => block(above: 0.85em, below: 0.35em)[
    #set text(size: 9.6pt, weight: "bold")
    #it
  ]

  set math.equation(numbering: "(1)")
  show math.equation: set text(size: 9.4pt)

  show figure: set block(breakable: false)
  show figure.caption: set text(size: 8.1pt)
  show figure.where(kind: table): set figure.caption(position: top)
  show figure.where(kind: "algorithm"): set figure.caption(position: top)

  set table(inset: (x: 3pt, y: 1.8pt))

  // --- title block -------------------------------------------------------
  block(width: 100%)[
    #align(center)[
      #text(size: 16.5pt, weight: "bold")[#title]
      #v(0.9em)
      #for (i, a) in authors.enumerate() {
        text(size: 10pt)[#a.name#super[#a.marker]]
        if i < authors.len() - 1 { text(size: 10pt)[, ] }
      }
      #v(0.55em)
      #let unique-affils = ()
      #let unique-markers = ()
      #for a in authors {
        if not unique-affils.contains(a.affiliation) {
          let markers = authors.filter(x => x.affiliation == a.affiliation).map(x => x.marker)
          unique-affils.push(a.affiliation)
          unique-markers.push(markers.join(","))
        }
      }
      #for (i, affil) in unique-affils.enumerate() {
        text(size: 8pt, style: "italic")[#super(unique-markers.at(i)) #affil]
        linebreak()
      }
    ]
    #v(1.0em)
    #block(
      inset: (x: 14pt, y: 8pt),
      stroke: (top: 0.6pt + luma(120), bottom: 0.6pt + luma(120)),
      width: 100%,
    )[
      #text(size: 8.2pt)[
        #text(weight: "bold")[Abstrak] #h(0.4em) #abstract
      ]
      #v(0.45em)
      #text(size: 8.2pt)[
        #text(weight: "bold")[Kata kunci:] #h(0.4em) #keywords.join(", ")
      ]
    ]
    #v(0.9em)
  ]

  // --- body --------------------------------------------------------------
  columns(2, gutter: 5.2mm)[#body]

  // --- appendix (full width, own page) -----------------------------------
  pagebreak()
  set par(first-line-indent: (amount: 0pt, all: false))
  set text(size: 8.6pt)
  appendix-body
}

#let tbd = text(fill: luma(110))[—]

// Three-line (booktabs) table. `head` and `rows` are arrays of cell content.
#let t3(
  head,
  rows,
  align: center,
  size: 8.1pt,
  inset-y: 1.7pt,
  widths: none,
) = {
  set text(size: size, hyphenate: false)
  table(
    columns: if widths == none { (1fr,) * head.len() } else { widths },
    stroke: none,
    align: align,
    inset: (x: 2.6pt, y: inset-y),
    table.hline(stroke: 0.7pt),
    ..head.map(h => text(weight: "bold")[#h]),
    table.hline(stroke: 0.4pt),
    ..rows.flatten(),
    table.hline(stroke: 0.7pt),
  )
}

// Boxed stage used by the pipeline figure.
#let stage(title, body) = block(
  width: 100%,
  inset: (x: 5pt, y: 4pt),
  radius: 1.5pt,
  stroke: 0.45pt + luma(90),
  fill: luma(247),
)[
  #text(size: 7.8pt, weight: "bold")[#title] \
  #text(size: 7.2pt)[#body]
]

#let arrow = align(center)[#text(size: 9pt)[↓]]
