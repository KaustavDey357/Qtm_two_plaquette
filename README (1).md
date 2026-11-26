# Two-plaquette U(1) quantum link model

A small script that builds the simplest lattice gauge theory where something interesting happens: two square plaquettes sharing an edge, with a spin-1/2 on every link. It's meant for poking at, not for performance. The whole thing runs in under a second.

## Run it

```
pip install numpy
python qlm_two_plaquette.py
```

That's all. No arguments, no config files. To change the couplings, edit `J` and `LAM` at the top of the script.

## The lattice

```
(0,1)--h2--(1,1)--h3--(2,1)
  v0         v1         v2
(0,0)--h0--(1,0)--h1--(2,0)
```

Seven links, so 2^7 = 128 raw states. Each link is a spin-1/2 with E = S^z, U = S^+ and U† = S^-. An up spin means the electric flux points along the link's orientation (right or up). Down means it points against it. The script prints every state as a little drawing of arrows so you can see what's going on.

The Hamiltonian is

```
H = -J * sum_p (U_p + U_p†)  +  lambda * sum_p (U_p + U_p†)^2
```

where U_p is the product of the four link operators around plaquette p. The first term flips a plaquette from clockwise to anticlockwise circulation (or back). The second term is 1 on a plaquette that can flip and 0 on one that can't, so it just counts flippable plaquettes.

## What the output shows

1. One physical state, with each operator applied to it separately. You see U_p and U_p† act, then the kinetic term, then the potential term.
2. H written out as a matrix on the Gauss-law subspace, with a check that H never takes you out of it.
3. The flip pairs. Two states connected by a plaquette flip form a 2x2 block with -J off the diagonal.
4. A diagonalisation, plus a check that H v = E v holds for every eigenvector.

With J = 1 and lambda = 0.5 you get three eigenvalues: -0.686, 0.5 and 2.186. Only three states survive Gauss's law, and they sit in a chain A, B, C. The middle one has both plaquettes flippable. The combination (A - C)/sqrt(2) never touches B, which is why its energy is exactly lambda.

## One choice you should know about

Sites with three links can't satisfy "flux in equals flux out" when each link carries plus or minus 1/2. So those sites get a staggered background charge of +1/2 or -1/2, alternating with the checkerboard parity of the site. The corner sites have two links and get no charge. This choice is what shrinks the physical space to three states. If you want periodic boundaries, or a different sign convention, the place to change it is the `charge()` function. Expect a different count of physical states if you do.

## Where this goes next

The obvious extension is a longer ladder. You'd only need to add sites, links and plaquettes to the geometry lists at the top, since everything else is built from them. At that point you can start counting zero modes of the kinetic term, which is the setting of Banerjee and Sen (PRL 126, 220601, 2021). I haven't checked this script against their numbers, so treat any comparison as something to verify yourself.
