# Work Journal for MSc Project - Vatsal Ramanuj
## Building Long-Short Graph based portfolios

Date: 30 Nov 2026
Maybe we can use correlation based methods for graphs
- Plane Maximally Filtered Graphs (2006)
- Triangulated Maximally Filtered Graphs (2015) - approximate solution to weighted maximally filtered graphs
- TODO:
	- Separate negative and positive graphs
	- $L = L^+ - L^-$,  $D = D^+ - D^-$
Papers:
- Correlation based networks of equity returns sampled at different time horizons
- Scalable clustering of signed networks using balance normalized cut
- Plane Maximally Filtered Graphs (2006)
- Triangulated Maximally Filtered Graphs (2015) 
- Spectral Analysis of Signed Graphs for Clustering, Prediction and Visualization

Date: 1 Dec 2026
TODO:
* Read papers in the following order:
	* Scalable clustering of signed networks using balance normalized cut
	* Spectral Analysis of Signed Graphs for Clustering, Prediction and Visualization
	* Plane Maximally Filtered Graphs (2006)
	* Triangulated Maximally Filtered Graphs (2015) 
remarks
1. Is the correlation graph weakly balanced?
2. $\displaystyle\min_{x}(x^T\tilde{L}x)$ is equivalent to minimizing sum of positive edges across clusters and minimizing sum of negative edges within clusters. Where $\tilde{L} = \tilde{D} - A$ and $\tilde{D_{ii}} = \Sigma{|A_{ij}|}$
3. where indicator vector $x$ has this form:
   $x_i = \begin{cases} \frac{1}{2}(\sqrt{|c2|/|c1|} + \sqrt{|c1|/|c2|}) & i \ in \ c1 \\  -\frac{1}{2}(\sqrt{|c2|/|c1|} + \sqrt{|c1|/|c2|}) & i \ not\  in\  c1\end{cases}$
	1. This is for 2 way clustering only though. The paper (Scalable clustering of signed networks using balance normalized cut) shows that k-way extension of this is impossible.
4. Solution: Balanced Normalised Cut
	1. $\displaystyle\min_{\{x_1,\ldots,x_k\}\in I} \left(\sum_{c=1}^{k} \frac{x_c^T(D^+-A)x_c} {x_c^T\overline{D}x_c} \right)$
	2. $D^+_{ii} = \Sigma{A_{ij}^{+}}$
5. SPONGE claims to be better than this method


Date: 3 Dec 2026
1. Dimensionality reduction appears everywhere
2. Research Markowitz asset allocation