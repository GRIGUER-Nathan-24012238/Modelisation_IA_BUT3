Modélisation BUT3


# Rétropropagation : formules et code

Réseau de L couches, activation sigmoïde, coût quadratique.

## Notations

| Symbole | Signification | Dans le code |
|---|---|---|
| $a^0$ | entrée $x$ | `A_full[0]` |
| $a^l$ | activation de la couche $l$ | `A_full[l]` |
| $a^L$ | sortie du réseau | `A_full[-1]` |
| $y$ | cible | `Y_full` |
| $W^l$ | poids reliant la couche $l-1$ à la couche $l$ | `W[j]` avec $j = l-1$ |
| $\delta^l$ | erreur de la couche $l$ | `grad` |
| $\eta$ | pas d'apprentissage | `pas` |
| $m$ | nombre d'exemples | `len(Y_full)` |
| $a^l(1-a^l)$ | dérivée de la sigmoïde $\sigma'(z^l)$ | `derive_sigmoid(A_full[l])` |

Pour $L = 2$ on retrouve les formules avec $a^1$, $a^2$, $W^1$, $W^2$.

## Formules et code

| Étape | Formule générale | Code |
|---|---|---|
| Erreur de sortie ($l = L$) | $\delta^L = (a^L - y) \odot a^L(1 - a^L)$ | `grad = (A_full[-1] - Y_full) * derive_sigmoid(A_full[-1])` |
| Gradient ($l = L, \dots, 1$) | $\dfrac{\partial C}{\partial W^l} = \delta^l \,(a^{l-1})^T$ | `grad_acc_W[j] += np.transpose(grad) @ A_full[j]` |
| Erreur cachée ($l = L-1, \dots, 1$) | $\delta^l = \left((W^{l+1})^T \delta^{l+1}\right) \odot a^l(1 - a^l)$ | `grad = (grad @ np.array(W[j])) * derive_sigmoid(A_full[j])` |
| Mise à jour ($l = 1, \dots, L$) | $W^l \leftarrow W^l - \eta \, \dfrac{\partial C}{\partial W^l}$ | `W[j] - pas * grad_acc_W[j] / len(Y_full)` |

## Ordre d'exécution

1. Propagation avant : calcul de $a^1, \dots, a^L$ (stockés dans `A_full`).
2. Erreur de sortie $\delta^L$.
3. Pour $l = L$ à $1$ : accumulation du gradient $\delta^l (a^{l-1})^T$, puis calcul de $\delta^{l-1}$.
4. Mise à jour des $W^l$ avec la moyenne sur les $m$ exemples.

## Remarques

- Moyenne sur le lot : $\dfrac{\partial C}{\partial W^l} = \dfrac{1}{m} \sum_{k=1}^{m} \delta^{l,(k)} \, (a^{l-1,(k)})^T$. C'est la division par `len(Y_full)` dans la mise à jour.
- Dans le code, le lot est stocké en lignes (matrices de forme $m \times n$), donc les produits matriciels sont transposés par rapport aux formules : `np.transpose(grad) @ A_full[j]` donne $\sum_k \delta^{(k)} (a^{(k)})^T$, et `grad @ W[j]` correspond à $(W^T \delta)^T$.
- Le terme $a^l(1 - a^l)$ n'est valable que pour la sigmoïde : $\sigma'(z) = \sigma(z)(1 - \sigma(z))$.

## Chain rule

$$\frac{dz}{dx} = \frac{dz}{dy} \times \frac{dy}{dx}$$
