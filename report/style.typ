#let report(

  title: [Paper Title],
  subtitle: none,
  authors: (),

  abstract: none,

  index-terms: (),

  paper-size: "a4",
  bibliography: none,
  figure-supplement: [Fig.],

  // The paper's content.
  body
) = {
  // Set document metadata.
  set document(
    title: title, 
    author: authors.map(author => author.name),
  )

  set page(
    numbering: "arabic",
    header: none, 
    footer: none,
  )

  // Set the body font.
  set text(font: "TeX Gyre Termes", size: 10pt, spacing: .35em)

  // Enums numbering
  set enum(numbering: "1)a)i)")

  // Tables & figures
  show figure: set block(spacing: 15pt)
  show figure: set place(clearance: 15.5pt)
  show figure: set figure(gap: 5pt)

  show figure.where(kind: table): set text(size: 8pt)
  show figure.where(kind: image): set figure(supplement: figure-supplement, numbering: "1")
  show figure.caption: set align(start)

  // Adapt supplement in caption independently from supplement used for
  // references.
  set figure.caption(separator: [. ])
  show figure: fig => {
    let prefix = (
      if fig.kind == table [Table]
      else if fig.kind == image [Figure]
      else [#fig.supplement]
    )
    let numbers = numbering(fig.numbering, ..fig.counter.at(fig.location()))
    show figure.caption: it => block[*#prefix~#numbers#it.separator*#it.body]
    fig
  }

  // Code blocks
  show raw: set text(
    font: "TeX Gyre Cursor",
    ligatures: false,
    size: 1em / 0.9,
    spacing: 100%,
  )

  // Configure the page and multi-column properties.
  set columns(gutter: 12pt)
  set page(
    columns: 2,
    paper: paper-size,
    margin:
      (x: 40pt, top: 40pt, bottom: 60pt)
    
  )

  // Configure equation numbering and spacing.
  set math.equation(numbering: "(1)")
  show math.equation: set block(spacing: 1.65em)

  // Configure appearance of equation references
  show ref: it => {
    if it.element != none and it.element.func() == math.equation {
      // Override equation references.
      link(it.element.location(), numbering(
        it.element.numbering,
        ..counter(math.equation).at(it.element.location())
      ))
    } else {
      // Other references as usual.
      it
    }
  }

  // Configure lists.
  set enum(indent: 1pt, body-indent: 6pt)
  set list(indent: 1pt, body-indent: 6pt)

  set heading(numbering: "1.1. ")

  // Display the paper's title and authors at the top of the page,
  // spanning all columns (hence floating at the scope of the
  // columns' parent, which is the page).
  place(
    top,
    float: true,
    scope: "parent",
    clearance: 15pt,
    {
      v(4em)
      show std.title: set par(leading: 0.5em)
      show std.title: set text(size: 24pt, weight: "regular")
      show std.title: set block(below: 5.35mm)
      std.title()

      if subtitle != none [
        #set par(leading: 0.5em)
        #set text(size: 14pt, weight: "regular")
        #set block(below: 5.35mm)
        #subtitle
      ]
       
      
      // Display the authors list.
      if authors.len() > 1 {
        set par(leading: 0.6em)
        for i in range(calc.ceil(authors.len() / 3)) {
          let end = calc.min((i + 1) * 3, authors.len())
          let is-last = authors.len() == end
          let slice = authors.slice(i * 3, end)
          grid(
            columns: slice.len() * (1fr,),
            gutter: 12pt,
            ..slice.map(author => align(center, {
              text(size: 15pt, author.name)
              if "id" in author [
                \ #emph(author.id)
              ]
            }))
          )
        }
      } else if authors.len() == 1 {
        let author = authors.at(0)
        set par(leading: 0.6em)
        set text(size: 15pt)
        set block(below: 5.35mm)
        [By: #author.name - _ #author.id _ ]
      }



      set align(center)

      line(length:90%, stroke: gray)
    }
  )

  let frame(stroke) = (x, y) => (
    left: if x > 0 { 0pt } else { stroke },
    right: stroke,
    top: if y < 2 { stroke } else { 0pt },
    bottom: stroke,
  )
  
  set table( 
    columns: auto,
    align: (left, center),
    inset: (x: 6pt, y: 2pt),

    stroke: frame(1pt + rgb("21222C")),
    fill: (x, y) => if y > 0 and calc.rem(y, 2) == 0  { rgb("#efefef") },
  )
  
  set par(justify: true, first-line-indent: (amount: 1em, all: true), spacing: 0.5em, leading: 0.5em)

  // Compact lists
  set list(tight: true, indent: 0.5em)
  
  // Smaller captions
  show figure.caption: set text(size: 9pt)

  // Display the paper's contents.
  body

  // Display bibliography.
  bibliography
}