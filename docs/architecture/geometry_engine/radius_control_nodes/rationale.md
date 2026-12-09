Here is a clear, structured breakdown you can share with your colleague to explain why we are changing the geometry engine's mathematical approach.

### **The Core Goal**

Our neural network needs to output 6 control points to generate a closed spline (the fairing) around the payload. The challenge is *how* the network defines where those 6 points are located in space.

---

### **1. The Previous Approach: Cartesian Parameterization**

Initially, we planned to have the neural network predict standard Cartesian coordinates $(x, y)$ for each of the 6 control points.

* **The Problem:** The neural network acts essentially as a random guesser at the start of training. If it predicts the $(x, y)$ coordinates in a random, non-sequential order (e.g., predicting a point on the left, then the right, then the top), the mathematical spline will connect them in that exact order.


* 
**The Consequence:** The curve will cross over itself, creating a "bow-tie" shape. When our Python script tries to convert this self-intersecting curve into a solid 2D grid, the rasterization algorithm gets confused about what is "inside" vs. "outside" the fairing.


* 
**The Catastrophe:** This creates holes or 1-pixel-thick disconnected walls in the obstacle mask. When passed to the C++ Fluidchen solver, these invalid geometric features cause division-by-zero errors or infinite gradients, instantly crashing the solver with a NaN (Not a Number) cascade. If the C++ solver crashes, our CMA-ES training loop breaks.



---

### **2. The New Approach: Radial (Polar) Parameterization**

Instead of guessing freely in a 2D grid, we place the origin at the center of the payload. We then draw 6 imaginary spokes radiating outward at fixed angles (e.g., $0^\circ, 60^\circ, 120^\circ, 180^\circ, 240^\circ, 300^\circ$).

The neural network now only predicts **one value per point**: the radius $r$ (distance from the center) along each fixed spoke.

### **3. Why This is Better (The Benefits)**

| Feature | Cartesian $(x, y)$ | Radial $(r, \theta)$ with Fixed Angles |
| --- | --- | --- |
| **Geometry Validity** | Prone to self-intersections (bow-ties).

 | <br>**Guaranteed valid.** Points are naturally ordered sequentially in a circle, so the spline can *never* cross itself.

 |
| **Solver Stability** | High risk of crashing Fluidchen.

 | **Zero risk of geometry-based crashes**, allowing continuous, uninterrupted training. |
| **Search Space** | 12 output parameters (6 nodes $\times 2$ coordinates).

 | <br>**6 output parameters** (6 nodes $\times 1$ radius).

 |
| **CMA-ES Efficiency** | Slower to converge; higher risk of getting stuck in local drag minima.

 | <br>**Massively improved.** By halving the dimensionality, CMA-ES searches a much smaller mathematical space and optimizes the $C_d$ much faster.

 |
| **Domain Constraints** | Requires complex snapping to the closest 2D boundary.

 | **Simple clamping.** We just calculate the maximum allowed radius ($r_{max}$) for each fixed angle. If the network predicts $r > r_{max}$, we simply cap it at $r_{max}$.

 |

![](image.png)


**In short:** Shifting to fixed-angle polar coordinates removes the risk of simulation-crashing geometry, halves the complexity of the neural network, and will make the CMA-ES optimization loop run much faster.