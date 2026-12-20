#set document(title: "When can a change of basis protect old outputs under Adam?", date: none)
#set page(paper: "a4", margin: (x: 22mm, top: 22mm, bottom: 21mm),
  header: context [
    #set text(size: 8pt, fill: rgb("#365566"))
    ADAPTIVE OPTIMIZATION #h(1fr) RESEARCH NOTE  /  1.0
    #v(-4pt)
    #line(length: 100%, stroke: 0.5pt+rgb("#9eadb4"))
  ],
  footer: context [#set text(size: 8pt, fill: rgb("#365566"))
    SUBSPACES AND ADAM #h(1fr) #counter(page).display("1")])
#set text(font: "Libertinus Serif",size:11.4pt,lang:"en",fill:rgb("#192833"))
#set par(justify:true,leading:0.60em,spacing:0.8em)
#let teal = rgb("#006962")
#show heading: set text(fill:teal)
#show heading.where(level:1): set text(size:17pt)
#show heading.where(level:2): set text(size:12pt)
#show link: set text(fill:teal)
#let statement(body)=block(fill:rgb("#edf5f3"),width:100%,inset:9pt,radius:2pt,body)
#let ax(id,txt)=link("https://arxiv.org/abs/"+id,txt)
#let sgn = math.op("sgn")
#let diag = math.op("diag")
#let atan = math.op("arctan")
#let asin = math.op("arcsin")
#let acos = math.op("arccos")
#let head = text.with(fill:teal,weight:600)
#text(23pt,weight:650)[When can a change of basis protect \ old outputs under Adam?]
#v(5pt)
#text(12pt,fill:teal)[Sharp dimension and gain bounds for a frozen representation]
#v(7pt)

*Abstract.* A model can make exactly the same predictions in two coordinate systems and learn differently in each. We study a narrower design question. Can a fixed change of coordinates make every subsequent Adam step invisible on a specified subspace of old features? For a linear readout and zero stabilizer, the minimum ambient budget is a sum of strictly rounded reciprocal squared principal sines, with a separate rule for right angles. A positive stabilizer changes the answer even on an interval of gradient sizes bounded away from zero. With bounded singular values we derive the exact worst relative leakage under a first-step gain requirement when small gradients are allowed. These guarantees concern linear responses. In a small transfer study, widening the layerwise learning-rate menu nearly erased an apparent full-model penalty. A pre-adaptation gradient probe missed most harmful cases.

= 1. The decision before fine-tuning

Suppose an encoder produces features $h$ and the next operation is $W h$. Replace the features by $R h$ and the readout by $W R^(-1)$. The product is unchanged for every input. If the last encoder operation is an unconstrained linear map, the change can be folded into the weights. A nonlinearity, tied weights, or a normalization between the maps can invalidate this argument.

For example, let the old feature be $(7,1)$ and the new gradient $(0,1)$. With step size one and the descent sign suppressed, the sign update changes the old score by one. The rotation with rows $(3/5,4/5)$ and $(-4/5,3/5)$ sends the feature to $(5,-5)$ and the gradient to $(4/5,3/5)$. The sign update is now $(1,1)$. Its old response vanishes and its inner product with the new gradient is $7/5$. With positive stabilizer $e$, the rotated old response becomes $e/((4/5+e)(3/5+e))$. The same rotation has no effect on a plain gradient descent step pulled back to the original coordinates.

#statement[*Two questions have different answers.* A designer can test whether a prescribed gradient family admits exact protection. Even knowing the initial gradient does not generally decide whether the changed step will reduce the eventual task loss more.]

Let $U,V subset.eq RR^d$ be the old feature span and a subspace containing possible gradients of one row in original coordinates. We require a guarantee for all sequences in $V$. A known superset, such as the span of new inputs to a frozen head, gives a conservative test without new labels. A few observed gradients give no such guarantee. Rows can be handled separately when they share this envelope. The results require real arithmetic, fresh moments, fixed features, no decay, no clipping, and a positive learning rate.

== Main distinctions

At zero stabilizer, exact protection is a coordinate-counting problem. Allowing some relative leakage adds an angular tolerance when all training lengths matter. At positive stabilizer, arbitrarily small gradients instead expose a linear map. With a bound on stretching, its ability to redirect a gradient is limited by how much of that gradient it must preserve. Sections 2–7 derive these claims. Sections 8–9 test a cheap heuristic on accuracy and retention.

#pagebreak()
= 2. Which directions can Adam produce?

Treat a row gradient as a column $g$. The transformed gradient is $R g$. The update direction in original parameters, before applying the negative learning rate, is
$ y = R^T D_e(R g_1, dots, R g_t), quad
 (D_e)_i = (sum_(l=1)^t p_l (R g_l)_i) / (sqrt(sum_(l=1)^t q_l (R g_l)_i^2) + e). $
Here $e ≥ 0$ is the additive stabilizer outside the square root. The weights are the usual bias-corrected geometric weights $p_l=(1-beta_1)beta_1^(t-l)/(1-beta_1^t)$ and similarly for $q$ with $0<beta_2<1$, $0≤beta_1<1$. Take a zero quotient when the denominator is zero. Exact protection means $y perp U$ at every step. For $g != 0$ the first step satisfies $g^T y = sum_i (R g)_i^2 / (abs((R g)_i)+e)>0$. This is a local descent direction. It gives no finite-step loss guarantee.

== Lemma 1. A first-step test for all histories

For a fixed invertible $R$, restrict each coordinate to $R V$, discard zero restrictions, and flip signs so proportional restrictions have the same orientation. For $e=0$ group all proportional restrictions. For $e>0$ group only identical oriented restrictions. Then the span of all transformed updates is the span of the signed block indicators. It already equals the span of first steps. Consequently every old vector in $R U$ must have zero signed sum in each block, and this suffices.

*Proof for zero stabilizer.* A first step takes signs. For a representative form $f_j$, choose a point on its kernel off every other distinct kernel. This is possible since finitely many proper subspaces cannot cover a real vector space. With one block, zero suffices. Move a short distance to one side. The two sign vectors differ by a signed indicator, including the convention at zero. Conversely, every gradient history within one block has entries equal to positive multiples of a common scalar history after orientation. Its first moment scales linearly and the square root of its second moment scales by the same factor. Cancellation also holds at zero variance. Reversing the sign flips proves the assertion. $square$

*Proof for positive stabilizer.* Choose a generic $v in R V$ avoiding the zero sets of the nonzero restrictions and the sums and differences of inequivalent ones. Its distinct positive coordinate magnitudes are $b_1, dots,b_k$. A linear functional on the first steps at radii $t>0$, divided by $t$, has the form
$ F(t) = sum_(j=1)^k w_j / (e+t b_j), $
where $w_j$ is $b_j$ times the signed sum in its class, up to orientation. Clearing the denominators gives degree at most $k-1$. At $k$ distinct positive zeros it is identically zero. Evaluating the cleared numerator at $-e/b_j$ forces $w_j=0$. Conversely, histories on identical restrictions agree after orientation. Orthogonal complements give the span claim. $square$

The required number of radii on a line is sharp in general. With $k$ distinct magnitudes and only $k-1$ radii, a nonzero annihilator exists by dimension. Its numerator cannot also vanish at zero, by the same argument. Thus it need not annihilate the gradient. For instance $(4,-3)$ kills $(1/2,2/3)$ from $(1,2)$ at $e=t=1$, and fails at $t=2$.

#pagebreak()
= 3. A sharp dimension test

Write $r=dim V$. Let $s_i$ be the singular values of $P_(U^perp)|_V$ in increasing order, using the square roots of all $r$ eigenvalues of its Gram matrix. Thus $s_i=sin theta_i$ for the principal angles in $[0,pi/2]$, with extra orthogonal directions counted at one. For $V=0$ the budget is zero.
#statement[*Theorem 2.* For a single orthogonal change of coordinates, exact protection at $e=0$ is possible if and only if
$ sum_(i=1)^r B(s_i) ≤ d, quad B(s)=cases(infinity & quad "if" s=0, floor(1/s^2)+1 & quad "if" 0<s<1, 1 & quad "if" s=1). $
A squared sine of $1/2$ costs three slots. A squared sine slightly larger than $1/2$ costs two.]

*Necessity.* Fix an orthonormal basis of $R V$ as columns. On each nonzero oriented block of size $m_j$ write the rows as $a_j L_j$ with $a_j$ a positive unit column and $L_j$ a row. Stacking the rows $L_j$ gives $L^T L = I$. The squared projection onto the normalized indicator in this block contributes $c_j (L_j x)^2$ for input coefficients $x$, with $c_j=norm(a_j)_1^2/m_j$. We have $c_j=1$ for a singleton and $c_j>1/m_j$ otherwise, since every cross product is positive. Hence $B(sqrt(c_j))≤ m_j$.

Lemma 1 puts the indicator span in $(R U)^perp$. In principal coordinates,
$ L^T diag(c_j) L ⪯ diag(s_i^2). $
Sort $c_j$ increasingly. Then $c_i≤s_i^2$ for $i≤r$. Indeed if fewer than $i$ weights were at most $s_i^2$, a nonzero vector in the first $i$ principal directions could kill all those rows. The remaining rows would have strictly larger weighted energy than the displayed upper bound, by isometry. This proves the comparison even with ties and discarded zero rows. Positivity excludes zero sines. Summing the decreasing width function proves the bound.

*Sufficiency.* For $0<s_i<1$ write the principal vector as $v_i=s_i n_i + sqrt(1-s_i^2) u_i$ with $n_i in U^perp$ and $u_i in U$. Their union is orthonormal by the singular vector equations. Reserve $m=B(s_i)$ slots, sending $n_i$ to the flat unit vector and $u_i$ to
$ frac((m-1,-1,dots,-1),sqrt(m(m-1))). $
The tail of the image of $v_i$ is strictly positive exactly when $m s_i^2>1$. For $s_i=1$ use one slot for $v_i$ alone. These prescriptions extend to an orthogonal map by completing both orthonormal lists. Any unused old directions remain orthogonal to the flat vectors since their preimages belong to $U^perp$. Lemma 1 finishes the proof. $square$

For fixed $U,V$ the test concerns the given ambient dimension. The sum also gives the threshold if zero coordinates may be appended to a compatible pair. In designing an abstract pair, one must also fit the original subspaces, including any unpaired old dimensions.

#pagebreak()
= 4. Scale and the stabilizer

== Corollary 3. Bounded condition number

For $e=0$ and invertible $R$ with condition number at most $kappa ≥ 1$, apply Theorem 2 with each $theta_i$ replaced by
$ theta_i^* = min{pi/2, 2 atan(kappa tan(theta_i/2))}. $
Indeed the left orthogonal factor is free. For each vector the angle to its nearest old line can expand by at most the stated half-angle rule, by the generalized Wielandt inequality of #ax("1201.6294")[Lin and Sinnamon, Theorem 2.4]. Taking the first $i$ principal directions and using the min-max characterization bounds each transformed principal angle. To attain all bounds together, stretch the difference bisector relative to the sum bisector in every nontrivial principal plane by $min(kappa,cot(theta_i/2))$. The planes are mutually orthogonal. Leave coincident directions, right angles and the remaining space unchanged. Then apply the rotation of Theorem 2 to the resulting pair.

For $e>0$, exact protection by some allowed $R$ instead requires and suffices that all $theta_i^*=pi/2$. Indeed Lemma 1 forces $R V perp R U$ since $R V$ lies in the signed indicator span. Alternatively divide the response to $t g$ by $t$ and let $t$ decrease to zero to obtain $R^T R g/e$. Sufficiency follows by mapping the two orthogonal images to disjoint coordinate sets. For an already specified $R$, orthogonality alone need not suffice. At $e=1$, the orthogonal vectors $(2,-1)$ and $(1,2)$ have first-step response $1/3$. For rotations alone the existence test reduces to $U perp V$.

== Finite scales, approximate protection and drift

The positive-$e$ necessity also holds on any nontrivial radial interval in every direction by Lemma 1. There is a quantitative but potentially ill-conditioned version. If $F$ from that lemma satisfies $abs(F(t_l))≤delta_l$ at $k$ distinct positive nodes, then
$ abs(F(0)) ≤ sum_l delta_l product_j (1+t_l b_j/e)
  product_(h!=l) t_h/abs(t_l-t_h). $
Apply Lagrange interpolation at zero to $F(t) product_j (1+t b_j/e)$. Clustering the nodes or testing only far from the small-gradient regime can make this bound uninformative. A single-radius check can fail even in two dimensions.

For any history and $q_l>0$, weighted Cauchy-Schwarz gives $norm(y)≤ norm(R)_2 sqrt(d sum_l p_l^2/q_l)$. If each nonzero step has relative leakage at most $delta$, an old unit feature within distance $rho$ of $U$ sees absolute score drift at most $(delta+rho) sum_t eta_t norm(y_t)$ by orthogonal decomposition and the triangle inequality. This bound allows cancellation to be lost. For multiple logits a prediction is preserved if its initial margin exceeds the sum of the two corresponding drift bounds for every rival. There is no accuracy guarantee from a low-dimensional protected span alone.

For a readout matrix, apply the test to each row with the same $U$, $V$ and transformation. The control is local to those features. A bias update adds an independent offset unless it is frozen or modeled with an additional constant feature under a compatible transform.

#pagebreak()
= 5. Approximate protection over long histories

Absolute drift and relative direction answer different questions. With $e=0$ and constant positive learning rate, consider the sum before multiplication by the negative learning rate $Y_T=sum_(t=1)^T y_t$. Require
$ norm(P_U Y_T) ≤ delta norm(Y_T) $
for every horizon and every gradient history. Equivalently this limits the fraction of net displacement spent on old directions. The zero displacement is allowed. Take $0≤delta<1$ and $alpha=asin delta$.

#statement[*Theorem 4.* For condition number at most $kappa$, the cumulative requirement is feasible exactly when $dim U+r≤d$ and the budget of Theorem 2 fits after replacing each angle by
$ min{pi/2, 2 atan(kappa tan(min{pi/2,theta_i+alpha}/2))}. $
The order matters. The tolerance is measured in original coordinates. One may impose $sigma_min(R)=1$, so first-step gain is at least $norm(g)$.]

*Why all horizons matter.* Let $W$ be the span of pulled-back sign steps on generic gradients, meaning gradients where all active coordinates are nonzero. Crossing from one side of each kernel to the other isolates its indicator, so Lemma 1 gives $y_t in W$ and $dim W≥r$. Limits of the averages $Y_T/T$ contain the convex hull of the generic steps. To see this, concatenate constant runs of a finite list of such gradients, rounding each prescribed fraction of the horizon to an integer and assigning any remainder to the final run. The incoming moments are bounded by the largest absolute gradient coordinate and its square. After $n$ repetitions of coordinate $a!=0$, the uncorrected moments are
$ beta_1^n m_0+(1-beta_1^n)a, quad beta_2^n v_0+(1-beta_2^n)a^2. $
The bias corrections tend to one uniformly over all prefix lengths. The denominator is bounded below after the first repetition by $sqrt(1-beta_2)abs(a)$. Hence the errors tend uniformly to zero, and their averages vanish. Zero-length runs and structurally zero rows contribute nothing. Opposite generic steps are available. The convex hull therefore contains a positive multiple of every nonzero vector of $W$. By continuity and homogeneity the requirement is precisely $norm(P_U|_W)≤delta$.

*Proof of the test.* By taking adjoints $norm(P_W|_U)≤delta$. The projection onto $W^perp$ is injective on $U$. Its image $U'$ has the same dimension and each old line moves through at most $alpha$. Thus $dim U+r≤d$. Min-max on the first $i$ principal directions bounds each angle of $U'$ to $V$ by $min{pi/2,theta_i+alpha}$. The transform protects $U'$ exactly. Apply Corollary 3 for necessity.

Conversely rotate each old principal line away from its partner by up to $alpha$, stopping at a right angle. Coincidences use distinct fresh directions, available by the dimension bound. Keep unpaired old lines fixed. These planes give all target angles simultaneously. Corollary 3 protects that new old space exactly. Every vector perpendicular to it projects on $U$ with relative norm at most $sin alpha$ by the same planes. Scalar normalization of $R$ preserves the span and $norm(R g)_1 ≥ norm(g)$. $square$

At $d=2$, $U=V$ a line and $kappa=1$, this requires $delta>1/sqrt(2)$. The infimum fails at equality. This proof uses unbounded horizons. It gives a sufficient test at any fixed horizon.


#pagebreak()
= 6. Paying for first-step progress

A condition number alone allows global rescaling. Fix $1 ≤ sigma_min(R) ≤ sigma_max(R) ≤ kappa$, set $K=kappa^2$, take $V != {0}$ and $e>0$. Choose $gamma in [1,K]$. Require the following first-step gain at every magnitude $t=norm(g)>0$ in $V$,
$ g^T y ≥ (gamma t^2) / (e+sqrt(gamma) t). $
The objective is the supremum of $norm(P_U y)/norm(y)$ over all nonzero updates of histories of length at most $T≥1$, with arbitrary gradients in $V$. This includes small first steps.

#statement[*Theorem 5.* If $dim U+r>d$, the minimum worst relative leakage is one. Otherwise let $theta=theta_1$ (a right angle when $U=0$) and set
$ p=max{gamma,frac(2K,K+1)}, quad tau=sqrt((p-1)(K-p))/p. $
The exact minimum is $max{0,cos theta-tau sin theta}/sqrt(1+tau^2)$. It is attained by one fixed map, for all horizons simultaneously.]

*Gain.* Put $M=R^T R$. On a unit $v in V$ let $a=v^T M v$. The gain requirement is equivalent to $a≥gamma$ for all such vectors. Necessity follows on dividing by $t^2$ and taking the limit at zero. For sufficiency replace each $abs((R g)_i)$ in the denominator by $norm(R g)$. The resulting lower bound $x^2/(e+x)$ increases for $x≥0$.

*Lower bound.* As $t$ decreases to zero, $y(t v)/t$ tends to $M v/e$. Therefore the objective dominates $norm(P_U|_(M V))$. Dimension forces one if the two subspaces must intersect. Otherwise take a closest principal direction $v$. Its squared perpendicular displacement $b=norm(M v)^2-a^2$ satisfies
$ b ≤ (a-1)(K-a), quad b/a^2 ≤ tau^2. $
The first inequality is the Bhatia–Davis variance bound applied to the spectral weights of $v$ on $[1,K]$, or simply average $(lambda-1)(K-lambda)≥0$. The right side divided by $a^2$ increases up to $frac(2K,K+1)$ and then decreases. Thus the turn is at most $atan tau$. The triangle inequality for angles implies the claim. Equivalently project onto a closest unit vector in $U$ and bound the perpendicular contribution by $sqrt(b) sin theta$. The unrestricted turn is the classical positive-operator angle of Gustafson.

*Attainment.* Write $v_i=cos(theta_i)u_i+sin(theta_i)n_i$ and take $h_i=-sin(theta_i)u_i+cos(theta_i)n_i$. Use a spare orthogonal direction for $n_i$ at coincidence. There are enough because $d≥dim U+r$. On each such plane in the basis $(v_i,h_i)$ set
$ M_i=mat(p,z_i;z_i,K+1-p), quad z_i=p min{tau,cot theta_i}. $
Use $cot 0=+infinity$. For right angles and on the remaining space take $p I$. Both $M_i-I$ and $K I-M_i$ are positive semidefinite by their determinants. The images turn toward $U^perp$ by precisely the available angle, capped at a right angle.

#pagebreak()
= 7. What the guarantee buys

To finish Theorem 5, the images $M v_i$ are mutually orthogonal and so are their nonzero old projections. Their largest relative projection is the formula in the theorem. Take $R=Q M^(1/2)$ with $Q$ orthogonal sending $M^(1/2)V$ to a coordinate subspace. Every transformed history stays supported there, so every pulled-back step lies in $R^T R V=M V$. First steps along that coordinate basis also attain the individual ratios. $square$

With $cos theta=0.8$ and $kappa=2$, the optimal worst relative leakage is $0.28$ at $gamma=1$, about $0.468$ at $gamma=3$, and $0.8$ at $gamma=4$. Insisting on more minimum progress can cost protection. At $gamma=1$ zero leakage requires $cos theta≤(K-1)/(K+1)$, precisely the right-angle threshold of Corollary 3. The uniform small-gradient hypothesis matters. The lower bound for approximate protection need not follow on a finite annulus. The construction still gives an upper bound there.

== First-order information cannot decide finite loss

Two losses $L_h(z)=1-z+h z^2/2$ at zero have identical values and derivatives for $h=1,4$. A scalar coordinate rescaling can replace a positive displacement $1/4$ by $1/2$ in an ideal sign step. The longer step wins for $h=1$ and loses for $h=4$. A rule seeing only the initial value, features and gradient cannot always choose. This example allows different losses. It does not exclude predictors that observe curvature or evaluate virtual endpoints.

== Two trainable matrices

For a product $B A$ set $A'=R A$ and $B'=B R^(-1)$. After one simultaneous update the product change is exactly
$ Delta B' A' + B' Delta A' + Delta B' Delta A'. $
Starting at scalar $A=B=1$, target $25/16$, squared error and ideal step $1/4$, the original and rescaled ($R=2$) products after updating only $B'$ are $5/4$ and $3/2$. The rescaled product is closer. Updating both gives $25/16$ and $27/16$. The ordering reverses. Independent rates can remove this scalar effect.

Even disjoint feature supports may cease to protect. Take $A=mat(1,0;-1,1)$, $B=(1,1)$, old input $(1,1)$ and new input $(0,1)$ as columns. Their features are the two axes. For a unit positive output derivative and effective first step $0<h<1$, updating the head leaves the old output at one. Updating both changes it to $(1-h)^2$.

For positive coordinate scales $w'=a w$, Adam in the original parameters uses effective rate $eta/a$ and stabilizer $a e$ after pullback. To preserve the decay factor in AdamW one must also multiply the original-coordinate decay coefficient by $a$. This is the transport identity in SIB and Kim, discussed in Section 10. A PCA rotation followed by scaling therefore amounts to a rotated optimizer with channelwise adjustments. Comparing only global rates can miss the main competitor.

To see the transport, let $m$ and $v$ be the original first and second moments. At matched iterates, chain rule and exponentiation of the fixed scale give $m'=m/a$ and $v'=v/a^2$ by induction, also after bias correction. Divide the transformed parameter update by $a$ and substitute. Common stochastic draws and compatible initial states are essential. In the supplementary product check, over 25 steps, transporting the rates and stabilizers matched the endpoint product to within $10^(-11)$ in double precision. Changing rates alone did not.

#pagebreak()
= 8. A transfer experiment

The experiment asks whether a promising *approximate whitening* survives a change of trainable layers. It does not train with the exact block construction. We used two sources and fixed the main choices before scoring. All scores below are means across training seeds. The development study that suggested this question used different parallel treebanks.

*Tagging.* We trained a 567,296-parameter, one-block Transformer with hashed word and character features on 650 English EWT sentences. We adapted on 70 German GSD sentences. Both came from the training files of Universal Dependencies r2.16. Each evaluation used 200 held-out sentences per language, with up to 56 tokens per sentence. We used three seeds. *Digits.* A 3,424-parameter MLP trained on 700 images adapted on 180 other images shifted one pixel right or turned 90 degrees. Each condition used five seeds and 297 new test images. These shifts share an old model and examples. Rotation can make labels ambiguous. See the supplementary protocol for the fixed splits and selection rules.

We compared the original basis (I) with the uncentered old feature principal basis scaled by inverse RMS, normalized at the median eigenvalue and clipped to $[0.1,10]$ (S). Controls included PCA alone, ZCA, retention-gradient balancing (SIB adaptations), its reciprocal and scalar variants, PCA with the top quarter of readout update coordinates removed (P), and equal-weight old replay (R). Replay adds an old batch per step. SIB uses an old labeled batch. P projects the head only. These controls have different data and compute costs. Our SIB channel variant uses old cross-entropy gradients on 16 examples with a multiplier clipped to $[0.1,10]$. Our P arm projects the Adam displacement after moment normalization, leaving the other layer updates untouched.

Each arm ran 30 Adam steps on matching minibatches. Dropout was disabled for adaptation in every scope and separately enabled for I and S. We selected by new validation accuracy, breaking ties by lower cross-entropy (CE), under two old validation caps. CE could increase by at most 0.075 nats and at most 10% of predictions could change. The original checkpoint was eligible. The primary menus had 9, 15 and 33 nonzero options for head, pair and full training, combining shared rates and independent layer rates. New test labels were excluded from selection.

#let results(..cells)=block(width:100%,[
#set text(size:10pt)
#set table(inset:(x:6pt,y:4pt),stroke:none,fill:(x,y)=> if y==0 {rgb("#dbece9")} else if calc.odd(y) {rgb("#f4f7f8")})
#table(columns:(1fr,auto,auto,auto,auto,auto,auto),align:(left,left,right,right,right,right,right),..cells)
])
#results([Task],[Scope],[I],[S],[P],[R],[S minus I],
[German],[Head],[32.08],[36.12],[35.50],[32.02],[+4.04],
[German],[Pair],[32.46],[34.76],[35.46],[32.71],[+2.30],
[German],[Full],[40.33],[33.01],[40.63],[41.59],[−7.32],
[Shift],[Head],[51.45],[64.92],[65.99],[52.53],[+13.47],
[Shift],[Pair],[52.73],[52.05],[54.28],[53.74],[−0.67],
[Shift],[Full],[51.52],[51.78],[53.13],[79.60],[+0.27],
[Turn],[Head],[11.18],[26.20],[15.08],[11.25],[+15.02],
[Turn],[Pair],[12.05],[13.94],[11.31],[11.72],[+1.89],
[Turn],[Full],[13.47],[13.13],[12.86],[21.01],[−0.34])
#text(9.4pt)[*Table 1.* New test accuracy (%) and paired differences in percentage points before rounding. Equal validation caps do not imply equal test retention. For the turned head, S exceeded at least one test cap in three of five seeds. All selected scores and failure cases accompany the paper.]

#pagebreak()
= 9. Stress tests and prediction errors

On German the primary head advantage had seed differences of $-0.13$, $+0.56$ and $+11.70$ points. The full-network differences were $-10.85$, $+0.99$ and $-12.10$. Full adaptation with dropout gave $-9.10$ on average. In the primary full setting I and S changed 7.30% and 4.59% of old test predictions and reduced old CE by 0.011 and 0.026 nats. Even the negative result came at different retention levels.

== Changing the search changes the decision

After seeing Table 1 we expanded the layerwise product equally for I, S, P and R. Each now had 105 nonzero full-network settings. This is an exploratory sensitivity check on the same test splits. On German the three S winners all used $5 times 10^(-5)$ for the upstream member $A$ of the pair. The corresponding rate for $B$ was 40 or 250 times larger. The repeated validation metrics of the shared candidates matched exactly.

#results([Task],[Scope],[I],[S],[P],[R],[S minus I],
[German],[Full],[41.89],[41.77],[43.84],[41.59],[−0.12],
[Shift],[Full],[52.66],[56.77],[67.81],[79.80],[+4.11],
[Turn],[Full],[13.87],[20.27],[20.61],[21.48],[+6.40])
#text(9.4pt)[*Table 2.* Expanded menus, new test accuracy (%). For German, old accuracy was 80.18%, 80.72%, 80.29% and 81.22% respectively. For Turn, I and S each exceeded an old test cap in three of five seeds.]

Mean full German arm times in Table 2 were 29.94, 29.30, 28.68 and 49.00 seconds on one RTX 4060 Laptop. These measurements include setup, probes, training and validation, excluding pretraining and test reruns. Truncating completed candidates at the shortest arm time per seed retained these four German means to two decimals. On the primary German head menu this truncation reduced the S advantage from 4.04 to 0.76 points. Timing depends on order and load.

== Could a cheap probe have warned us?

Before fitting, we used one labeled batch to form the zero-state Adam direction, extrapolated it for 30 steps without refreshing gradients and scored the resulting parameters on validation. We compared its preferred arm with a five-step selection using the same menus. We treated differences within 0.5 points as ties and compared to the fully tuned I/S test difference for each primary seed and scope.

The virtual probe classified 24 of 39 cases correctly, including only 3 of the 9 harmful cases. It called 4 of those beneficial and tied 2. Five steps got 14 of 39 correct. Always predicting benefit would get 27. The cases share models and data. A concrete failure is German full training, seed 67. The probe predicted $+0.84$ points and the test difference was $-12.10$. Neither approach reliably identified harm. This comparison concerns prediction of a selected test outcome, with the search itself part of the outcome.

#statement[*Decision cost.* Across the 39 paired cases, computing one-gradient virtual scores including arm setup took 7.8 seconds in total. The recorded first five actual steps including their validation took 23.8 seconds excluding setup. These are sums across CPU and GPU jobs. Selecting S only on a positive virtual signal and then tuning the chosen arm gave 36.60% mean accuracy versus 36.46% for always using S. Both had seven old test cap violations. These descriptive means weight each seed and scope equally.]


#pagebreak()
= 10. Prior results and scope

*Coordinate changes.* #ax("2305.13404")[Zhao, Gower, Walters and Yu] optimize along parameter symmetries. #ax("2608.05136v2")[Singh, Proposition 3.1 and Theorem 3.2], treats failure of equivariance and the structure of equivariant updates. #ax("2610.18085")[Kim, Theorem 2], gives necessary and sufficient transformations of AdamW hyperparameters with transported states. Rotational sensitivity and the rate identity are prior results.

*The closest intervention.* Catalan-Tatjer and Geiping's #link("https://openreview.net/attachment?id=p6MoyF2fiq&name=pdf")[SIB, Appendix C.1 and Algorithm 1], already uses function-preserving scaling to improve retention and identifies the channelwise effective rate. For $A'=A/alpha$, $B'=alpha B$, the two gradient norms become $alpha g_A$ and $g_B/alpha$. Equalizing them gives $alpha=sqrt(g_B/g_A)$. The indexed SIB algorithm and the #link("https://openreview.net/pdf/9174c70172c2e899fcb585bc863444d41d88e0ff.pdf#page=11")[HiLD algorithm] display reciprocal ratios under the indicated division convention. We tested both directions and do not infer author code behavior from those formulas. Our adjacent matrices and clip limit differ from the original setting. Indexed pages were available, but we could not verify the complete review history.

*Other interventions.* #ax("2103.07113")[Wang et al., Adam-NSCL], #ax("2103.09762")[Saha et al., Gradient Projection Memory], and #ax("2610.22293")[Chavan et al., Subspace Tuning], impose update or gradient constraints. #ax("2409.11321")[Vyas et al., SOAP], uses a changing preconditioner eigenbasis. #link("https://mohamad-amin.github.io/blog/toner/")[Mohamadi et al., Toner], uses input statistics. #ax("2612.16785")[Golestaneh et al.] analyze historical optimizer state in ungrafted Shampoo. #ax("2606.18024")[Hidekel and Raviv, Proposition 1], predicts cross-task drift for a linearized quadratic problem at convergence. #ax("2605.09044")[Wang et al.] analyze plasticity and optimization readiness. The guarantees here concern all readout gradient histories after one fixed transformation.

*Geometry.* We use classical principal vectors (Björck and Golub, 1973), the #link("https://mathworld.wolfram.com/PoincareSeparationTheorem.html")[compression inequality], #link("https://mathworld.wolfram.com/CauchyMatrix.html")[Cauchy matrix nonsingularity], the #link("https://doi.org/10.1080/00029890.2000.12005203")[Bhatia–Davis bound], and #link("https://doi.org/10.1515/spma-2016-0001")[Gustafson's operator angle]. The long-history argument uses ordinary Cesàro convergence and orthogonal projection. Our proposed contributions are the strict coordinate budget, its cumulative extension and the attainable gain-constrained leakage frontier for Adam. The analysis establishes no priority claim for the underlying geometry.

== Limitations and verification

The span assumption is demanding. One additional independent gradient can destroy a proportionality. Tiny numerical errors at structural zeros can create unit sign entries. An arbitrary initial moment outside the specified histories or decay of a nonzero old response can break protection. Momentum can cancel on a nonzero current gradient, as when $g_2=-beta_1 g_1$. The study neither certifies generalization nor identifies a training recipe for large models.

The supplementary Lean files prove the principal-coordinate criterion, the finite-radii implication, constant-run limits, and the scalar bounds for Theorem 5. Passage from arbitrary original subspaces through principal vectors, the extension to the unused old complement, the convex hull and simultaneous angle arguments, and the full matrix realization in Theorem 5 are paper arguments. The results are local computational checks and derivations, without external peer review. The research question and design were developed with OpenAI Codex, which assisted with proofs, code, experiments and writing. Data credit and reproduction details appear in the accompanying README.

#text(9.8pt)[*Data sources.* Universal Dependencies #link("https://universaldependencies.org/treebanks/en_ewt/")[English EWT] and #link("https://universaldependencies.org/treebanks/de_gsd/")[German GSD], training files from release 2.16. E. Alpaydin and C. Kaynak, #link("https://doi.org/10.24432/C50P49")[Optical Recognition of Handwritten Digits], UCI Machine Learning Repository, via scikit-learn. No examples or derived features are distributed.]

