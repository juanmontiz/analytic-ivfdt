# $i$-node IV-FDT metrics :

## Self-IV--FDT
$$
I_{\mathrm{self}}(i)
:=
\mathbf{I}_\infty^{(\mathrm{var})}(i,i),
$$


## Cross-IV--FDT (incoming) as the root-mean-square (RMS) of off-diagonal entries in row $i$:
$$
I_{\mathrm{cross}}(i)
:=
\left[
\frac{1}{N-1}
\sum_{\substack{j=1\\ j\neq i}}^N
\big(
\mathbf{I}_\infty^{(\mathrm{var})}(i,j)
\big)^2
\right]^{1/2},
$$

## Node-wise total IV--FDT metric:
$$
I_{\mathrm{tot}}(i)
:=
\left[
\frac{1}{N}
\sum_{j=1}^N
\big(
\mathbf{I}_\infty^{(\mathrm{var})}(i,j)
\big)^2
\right]^{1/2}.
$$
Using the definitions of $I_{\mathrm{self}}(i)$ and $I_{\mathrm{cross}}(i)$, this can be rewritten as

$$
I_{\mathrm{tot}}(i)
=
\left[
\frac{1}{N}
\Big(
I_{\mathrm{self}}(i)^2
+
(N-1)\,I_{\mathrm{cross}}(i)^2
\Big)
\right]^{1/2}
$$



## Skew-IV--FDT as the RMS of antisymmetric contributions involving node $i$:
$$
I_{\mathrm{skew}}(i)
:=
\left[
\frac{1}{N-1}
\sum_{\substack{j=1\\ j\neq i}}^N
\left(
\frac{
\mathbf{I}_\infty^{(\mathrm{var})}(i,j)
-
\mathbf{I}_\infty^{(\mathrm{var})}(j,i)
}{2}
\right)^2
\right]^{1/2},
$$


# global IV-FDT metrics:

$$
I_{\mathrm{self}}^{\mathrm{RMS}}
=
\left[
\frac{1}{N}
\sum_{i=1}^N
\big(
\mathbf{I}_\infty^{(\mathrm{var})}(i,i)
\big)^2
\right]^{1/2},
$$

$$
I_{\mathrm{cross}}^{\mathrm{RMS}}
=
\left[
\frac{1}{N(N-1)}
\sum_{\substack{i,j=1\\ i\neq j}}^N
\big(
\mathbf{I}_\infty^{(\mathrm{var})}(i,j)
\big)^2
\right]^{1/2},
$$

$$
I_{\mathrm{tot}}^{\mathrm{RMS}}
=
\left[
\frac{1}{N^2}
\sum_{i,j=1}^N
\big(
\mathbf{I}_\infty^{(\mathrm{var})}(i,j)
\big)^2
\right]^{1/2},
$$

$$
I_{\mathrm{skew}}^{\mathrm{RMS}}
=
\left[
\frac{1}{N(N-1)}
\sum_{\substack{i,j=1\\ i\neq j}}^N
\left(
\frac{\mathbf{I}_\infty^{(\mathrm{var})}(i,j)-\mathbf{I}_\infty^{(\mathrm{var})}(j,i)}{2}
\right)^2
\right]^{1/2}
$$
