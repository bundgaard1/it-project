#import "@preview/cetz:0.5.2"

#let system-diagram = {cetz.canvas({
  import cetz.draw: *

  // Global styling configurations
  let text-size = 11pt
  let block-fill-device = rgb("e2f0d9")
  let block-fill-server = rgb("fce4d6")
  let layer-fill = rgb("bdd7ee")
  let vector-fill-z = rgb("e1d5e7")
  let vector-fill-zhat = rgb("d5d5d5")
  let data-fill = rgb("fff2cc")
  
  // Helper function to draw a multi-layer neural network trapezoid/block
  let nn-block(name, pos, width, left-h, right-h, label-sub, layers) = {
    let x0 = pos.at(0)
    let x1 = x0 + width
    let y0_l = -left-h / 2
    let y1_l =  left-h / 2
    let y0_r = -right-h / 2
    let y1_r =  right-h / 2
    let padding = 0.2
    
    // Correct 0.5.2 grouping syntax using the body array
    group(name: name, {
      line((x0, y0_l), (x0, y1_l), (x1, y1_r), (x1, y0_r), close: true, fill: layer-fill, stroke: 0.75pt)
      
      // Internal neural network line decorations to mimic node layers
      let xs = range(0, layers.len()).map(i => x0 + padding + (width - 2 * padding) * (i / (layers.len() - 1)))
      for (i, layer_count) in layers.enumerate() {
        let x = xs.at(i)
        let y_step = if layer_count > 1 { left-h / (layer_count + 1) } else { 0 }

        for j in range(0, layer_count) {
          let y = if layer_count > 1 { y0_l + (j + 1) * y_step } else { 0 }
          circle((x, y), radius: 0.13, fill: rgb("4682b4"))

          if i > 0 and j < layers.at(i - 1) {
            let px = xs.at(i - 1)
            for k in range(0, layers.at(i - 1)) {
              let py = if layers.at(i - 1) > 1 { y0_l + (k + 1) * (left-h / (layers.at(i - 1) + 1)) } else { 0 }
              line((px, py), (x, y), stroke: 0.35pt)
            }
          }
        }
      }
      
      // Node circle overlays

      content((x0 + width/2, y0_l - 0.4), text(size: text-size, weight: "bold", label-sub))
    })
  }

  // Helper function to draw feature vectors (sliced rectangles)
  let feature-vector(name, pos, num-slices, fill-color, label-top) = {
    let w = 0.3
    let h_slice = 0.3
    let total-h = num-slices * h_slice
    
    group(name: name, {
      rect(pos, (pos.at(0) + w, pos.at(1) + total-h), fill: fill-color, stroke: 0.75pt)
      for i in range(1, num-slices) {
        let y = pos.at(1) + i * h_slice
        line((pos.at(0), y), (pos.at(0) + w, y), stroke: 0.5pt)
      }
      content((pos.at(0) + w/2, pos.at(1) + total-h + 0.3), text(size: text-size, math.italic(label-top)))
    })
  }

  // ==========================================
  // 1. BACKGROUND CONTAINERS & SYSTEM LABELS
  // ==========================================
  
  // On-device Network container
  rect((-0.5, -2.2), (4.7, 2.2), fill: block-fill-device, stroke: none, radius: 4pt)
  content((2.1, 1.9), text(size: text-size, weight: "bold", "On-device Network"))
  
  // AWGN Channel background block
  rect((4.9, -1.0), (6.4, 1.5), fill: rgb("d9d9d9"), stroke: none, radius: 2pt)
  
  // Server-based Network container
  rect((6.6, -2.2), (12.6, 2.2), fill: block-fill-server, stroke: none, radius: 4pt)
  content((9.4, 1.9), text(size: text-size, weight: "bold", "Server-based Network"))

  // ==========================================
  // 2. DATA NODES, NETWORKS, AND VECTORS
  // ==========================================
  
  // Input Node X
  rect((0.0, -0.4), (0.7, 0.4), fill: data-fill, stroke: 0.75pt, name: "X")
  content("X.center", text(size: 13pt, math.italic("x")))
  
  // JSCC Encoder (dashed containment box + internal network block)
  // rect((0.9, -1.6), (3.5, 1.2), radius: 4pt)
  nn-block("EncoderNet", (1.4, 0), 2.0, 2.8, 1.6, "JSCC Encoder", (4,3,2))
  
  // Feature Vector Z
  feature-vector("Z-vec", (4.0, -0.9), 6, vector-fill-z, "z")
  content((4.15, -1.2), text(size: text-size, "Feature\nVector"), anchor: "north")

  // AWGN Channel element
  circle((5.65, 0), radius: 0.25, stroke: 1pt, name: "Plus")
  line((5.4, 0), (5.9, 0), stroke: 1pt)
  line((5.65, -0.25), (5.65, 0.25), stroke: 1pt)
  
  // Noise epsilon arrow input
  content((5.65, 1.1), text(size: 14pt, math.italic("ϵ")), name: "epsion")
  content((5.65, -0.4), text(size: text-size, "Channel"), anchor: "north")

  // Corrupted Vector Z-hat
  feature-vector("Zhat-vec", (7.3, -0.9), 6, vector-fill-zhat, "ẑ")
  content((7.55, -1.2), text(size: text-size, "Corrupted\nVector"), anchor: "north")

  // Inference Layer Subnetwork Block
  nn-block("InferenceBlock", (8.75, -1.45), 2, 2.2, 2.2, "Inference", (4,4,4))
  // content((9.75, -1.45), text(size: text-size, weight: "bold", "Inference"))

  // Final Output Node Y-hat
  rect((11.6, -0.4), (12.3, 0.4), fill: data-fill, stroke: 0.75pt, name: "Yhat")
  content("Yhat.center", text(size: 13pt, math.italic("ŷ")))

  // // ==========================================
  // // 3. SIGNAL ROUTING ARROWS
  // // ==========================================
  
  line("X.east", (1.4, 0), mark: (end: "stealth"))
  line((3.4, 0), (4.0, 0), mark: (end: "stealth"))
  line((4.3, 0), "Plus.west", mark: (end: "stealth"))
  line("Plus.east", (7.3, 0), mark: (end: "stealth"))
  line("epsion.south", "Plus.north", mark: (end: "stealth"))
  line((7.6, 0), (8.75, 0), mark: (end: "stealth"))
  line((10.75, 0), "Yhat.west", mark: (end: "stealth"))
})}

#system-diagram