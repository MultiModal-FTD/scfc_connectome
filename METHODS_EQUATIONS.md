# Methods mapping and copyable equations

For subject `s` and visit `t`, structural and functional matrices are

\[
\mathbf S_{s,t},\mathbf F_{s,t}\in\mathbb R^{116\times116}.
\]

Functional connectivity is Fisher transformed:

\[
F^{(ij)}_{s,t}=\operatorname{arctanh}(r^{(ij)}_{s,t}).
\]

The upper triangle has

\[
E=\frac{116(116-1)}{2}=6670
\]

edges, giving

\[
\mathbf x_{s,t}=\operatorname{vech}(\mathbf S_{s,t}),\qquad
\mathbf y_{s,t}=\operatorname{vech}(\mathbf F_{s,t}).
\]

Longitudinal changes are

\[
\Delta\mathbf S_s^{0\to16}=\mathbf S_{s,M016}-\mathbf S_{s,M000},
\qquad
\Delta\mathbf F_s^{0\to16}=\mathbf F_{s,M016}-\mathbf F_{s,M000},
\]

\[
\Delta\mathbf S_s^{16\to32}=\mathbf S_{s,M032}-\mathbf S_{s,M016},
\qquad
\Delta\mathbf F_s^{16\to32}=\mathbf F_{s,M032}-\mathbf F_{s,M016}.
\]

For PLS, edge variables are centered/scaled across subjects and arranged into subject × edge matrices `X` and `Y`. The cross-block covariance is

\[
\mathbf C_{SF}=\frac{1}{N-1}\mathbf X^\top\mathbf Y,
\]

with SVD

\[
\mathbf C_{SF}=\mathbf U\mathbf\Sigma\mathbf V^\top.
\]

Subject latent scores are

\[
T^{SC}_{s,k}=\mathbf x_s\mathbf u_k,
\qquad
T^{FC}_{s,k}=\mathbf y_s\mathbf v_k.
\]

The four primary models are

\[
SC_{M000}\leftrightarrow FC_{M000},
\]

\[
\Delta SC_{0\to16}\leftrightarrow\Delta FC_{0\to16},
\]

\[
\Delta SC_{16\to32}\leftrightarrow\Delta FC_{16\to32},
\]

and the temporally ordered model

\[
\Delta SC_{0\to16}\rightarrow\Delta FC_{16\to32}.
\]

Baseline PLS axes are frozen and all visits are projected onto the same latent coordinate system:

\[
T^{SC}_{s,t,k}=\mathbf x_{s,t}\mathbf u_k,
\qquad
T^{FC}_{s,t,k}=\mathbf y_{s,t}\mathbf v_k.
\]

The longitudinal GAMM is

\[
T^{FC}_{s,t,k}=\beta_0+f_1(T^{SC}_{s,t,k})+f_2(\tau_{s,t})+ti(T^{SC}_{s,t,k},\tau_{s,t})+b_s+\epsilon_{s,t}.
\]

Finally, structure–function residual resilience/vulnerability is

\[
R^{SF}_{s,t,k}=T^{FC,obs}_{s,t,k}-\widehat T^{FC}_{s,t,k}.
\]
