python3 -c "
N = 256
h = 1.0 / (N + 1)
print(f'N={N}, h={h:.8f}')
print(f'h*h={h*h:.10f}')
print(f'-2.0/(h*h) = {-2.0/(h*h):.1f}')
print(f' 1.0/(h*h) = { 1.0/(h*h):.1f}')
print()
# For interior points: -u''(x) = 1
# Discrete: diag*psi[i] + offdiag*psi[i-1] + offdiag*psi[i+1] = 1
# With psi=0: residual[i] = 1 (approx, neglecting boundary effects)
# Sum: 256

# Now with CORRECT h for Dirichlet: h = 1/(N-1)
h2 = 1.0 / (N - 1)
print(f'CORRECT: h={h2:.8f}')
print(f'-2.0/(h*h) = {-2.0/(h2*h2):.1f}')
print(f' 1.0/(h*h) = { 1.0/(h2*h2):.1f}')
print(f'Initial residual sum = {N} (b=[1,1,...,1])')
print()

# Check: what is the CORRECT Laplacian for -u''=1?
# Discrete: (psi[i-1] - 2*psi[i] + psi[i+1])/h^2 = 1
# Matrix form: diag = -2/h^2, offdiag = 1/h^2
print('Matrix: diag=-2/h^2, offdiag=1/h^2')
print(f'diag = {-2.0/(h2*h2):.1f}, offdiag = {1.0/(h2*h2):.1f}')
# A*[1,...,1] = diag + 2*offdiag at interior = -2/h^2 + 2/h^2 = 0
# residual = b - A*psi = [1,...,1] - 0 = [1,...,1]
# norm = N = 256
print(f'A*[1,1,...,1] at interior ~ 0')
print(f'Residual = {N} (CORRECT!)')
print()

# But code uses WRONG h: h_code = 1/(N+1) = 1/257
print('Code uses: h = 1/(N+1) = 1/257')
h3 = 1.0/257
print(f'-2.0/(h*h) = {-2.0/(h3*h3):.1f}')
print(f' 1.0/(h*h) = { 1.0/(h3*h3):.1f}')
print('These are just slightly different from correct, not 257x off!')
print()

# Check: what if offdiag is interpreted as +1 instead of 1/h^2?
print('Possible bug: code stores offdiag as 1.0f/(h*h) = 66049')
print('But what if GPU reads it as int32 1?')
print('A*p with p=0: v[0] = offdiag*p[0] + diag*p[0] = 0')
print('Still v[0]=0, residual=1')
print()

# Let me check: what's 66049 * 257?
print(f'66049 * 257 = {66049 * 257}')
print('Not obviously related to 132098')
print()

# ACTUAL: A.values[0] = -132098
print(f'A.values[0] = -132098')
print(f'-132098 / 257 = {-132098.0 / 257:.2f}')
print(f'2 * 257 = {2*257}')
print('-132098 is close to -2 * 66049 = -132098!')
print('So A.values[0] = -2 * (1/(1/257)^2) = -2 * 66049 = -132098')
print('This is CORRECT for h=1/257: diag = -2/h^2 = -2 * 257^2 = -132098')
print()
print('The code is CORRECT for the negative Laplacian!')
print('But BiCGStab assumes POSITIVE definite A*x=b')
print('For -u\" = 1, A is NEGATIVE definite')
print('Need to solve u\" = -1 (flip sign), or use A = -L instead')
"
