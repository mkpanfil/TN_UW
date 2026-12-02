using ITensors, ITensorMPS,BenchmarkTools,Plots,LinearAlgebra,Polynomials,Dates,Base.Threads,ITensorCorrelators,LsqFit,FFTW,JLD2,Distributions,MKL
ENV["JULIA_NUM_THREADS"] = 16
println("Number of threads: ", nthreads())

# ---- functions taken from functions.jl ----

function ent(psi, b)
    psi = orthogonalize!(psi, b)
    U, S, V = svd(psi[b], (linkinds(psi, b-1)..., siteinds(psi, b)...))
    SvN = 0.0
    for n in 1:ITensors.dim(S, 1)
        p = S[n, n]^2
        if p > 0
            SvN -= p * log(p)
        end
    end
    return SvN
end

function ent_renyi(psi, b, alpha_renyi)
    psi = orthogonalize!(psi, b)
    U, S, V = svd(psi[b], (linkinds(psi, b-1)..., siteinds(psi, b)...))

    if alpha_renyi == 1
        # fallback to von Neumann
        SvN = 0.0
        for n in 1:ITensors.dim(S, 1)
            p = S[n, n]^2
            if p > 0
                SvN -= p * log(p)
            end
        end
        return SvN
    end

    s = 0.0
    for n in 1:ITensors.dim(S, 1)
        p = S[n, n]^2
        if p > 0
            s += p^alpha_renyi
        end
    end

    return log(s) / (1 - alpha_renyi)
end


function ent_renyi0(psi, b)
    tol=1e-12
    psi = orthogonalize!(psi, b)
    _, S, _ = svd(psi[b], (linkinds(psi, b-1)..., siteinds(psi, b)...))

    rank = 0
    for n in 1:ITensors.dim(S, 1)
        if S[n,n]^2 > tol
            rank += 1
        end
    end

    return log(rank)
end

function ent_renyi_inf(psi, b)
    psi = orthogonalize!(psi, b)
    _, S, _ = svd(psi[b], (linkinds(psi, b-1)..., siteinds(psi, b)...))

    pmax = 0.0
    for n in 1:ITensors.dim(S, 1)
        p = S[n,n]^2
        pmax = max(pmax, p)
    end

    return -log(pmax)
end

function compute_and_plot_entanglement(psi,t,DeltaL0,DeltaR0)

    N = length(psi)
    mid::Int64=N/2

    entropies = Float64[]

    bonds = collect(1:N-1)
    
    for b in bonds
        push!(entropies, ent(psi, b))
    end

    textfilename = "Entanglement_entropy_ent_N_$(N)_DeltaL0_$(DeltaL0)_DeltaR0_$(DeltaR0)_OBC_stot.csv"
    open(textfilename, "a") do file

        row = join(["$(t)"; map(string, entropies)], ",")
        println(file, row)
    end
end


function compute_and_plot_entanglement_renyi(psi,t,alpha_renyi,DeltaL0,DeltaR0)

    N = length(psi)
    mid::Int64=N/2

    entropies = Float64[]

    bonds = collect(1:N-1)
    
    for b in bonds
        push!(entropies, ent_renyi(psi, b, alpha_renyi))
    end

    textfilename = "Entanglement_entropy_renyi_$(alpha_renyi)_N_$(N)_DeltaL0_$(DeltaL0)_DeltaR0_$(DeltaR0)_OBC_stot.csv"
    open(textfilename, "a") do file

        row = join(["$(t)"; map(string, entropies)], ",")
        println(file, row)
    end
end


function compute_and_plot_entanglement_renyi0(psi,t,DeltaL0,DeltaR0)

    N = length(psi)
    mid::Int64=N/2

    entropies = Float64[]

    bonds = collect(1:N-1)
    
    for b in bonds
        push!(entropies, ent_renyi0(psi, b))
    end

    textfilename = "Entanglement_entropy_renyi0_N_$(N)_DeltaL0_$(DeltaL0)_DeltaR0_$(DeltaR0)_OBC_stot.csv"
    open(textfilename, "a") do file

        row = join(["$(t)"; map(string, entropies)], ",")
        println(file, row)
    end
end

function compute_and_plot_entanglement_renyi_inf_(psi,t,DeltaL0,DeltaR0)

    N = length(psi)
    mid::Int64=N/2

    entropies = Float64[]

    bonds = collect(1:N-1)
    
    for b in bonds
        push!(entropies, ent_renyi_inf(psi, b))
    end

    textfilename = "Entanglement_entropy_renyi_inf__N_$(N)_DeltaL0_$(DeltaL0)_DeltaR0_$(DeltaR0)_OBC_stot.csv"
    open(textfilename, "a") do file

        row = join(["$(t)"; map(string, entropies)], ",")
        println(file, row)
    end
end

# ---- end of functions from functions.jl ----


function c2_current(psi,i)
    c2xy_iip1::Float64= real(correlation_matrix(psi, "Sx", "Sy"; sites=i:i+1)[2])
    c2yx_iip1::Float64= real(correlation_matrix(psi, "Sy", "Sx"; sites=i:i+1)[2])
    return (c2pm_iip1-c2mp_iip1)
end
#=
function c2_correlation(psi,i)
    c2xy_iip1::Float64= real(correlation_matrix(psi, "Sz", "Sz"; sites=i:i+1)[2])
    c2yx_iip1::Float64= real(correlation_matrix(psi, "Sy", "Sx"; sites=i:i+1)[2])
    return (c2pm_iip1-c2mp_iip1)
end
=#
function mident(psi,place)
    L = length(psi)
    b::Int64=place
    psi = orthogonalize!(psi, b)
    U,S,V = svd(psi[b], (linkinds(psi, b-1)..., siteinds(psi, b)...))
    SvN = 0.0
    for n=1:ITensors.dim(S, 1)
        p = S[n,n]^2
        SvN -= p * log(p)
    end
    return SvN
end

DeltaR0_list=[0.5]
for DeltaR0 in DeltaR0_list
  N = 48
  cutoff = 1E-8
  tau = 0.1
  ttotal = 60.0

  # --- Couplings ---
  DeltaL0 = 0.5
  #DeltaR0

  s = siteinds("S=1/2", N; conserve_qns=false)
  sites=s
  c = div(N, 2)

  # ------------------------
  # Build H0 (before quench)
  # ------------------------
  ampo = AutoMPO()
  for j in 1:N-1
    if j < c
      Delta = DeltaL0
    elseif j > c
      Delta = DeltaR0
    else
      Delta = 0.0        # middle before quench
    end

    add!(ampo, 0.5, "S+", j, "S-", j+1)
    add!(ampo, 0.5, "S-", j, "S+", j+1)
    add!(ampo, Delta,   "Sz", j, "Sz", j+1)
  end
  H0 = MPO(ampo, s)

  ampo = AutoMPO()
  for j in 1:N-1
    if j < c
      Delta = DeltaL0
    elseif j > c
      Delta = DeltaR0
    else
      Delta = DeltaR0        # middle after quench
    end

    add!(ampo, 0.5, "S+", j, "S-", j+1)
    add!(ampo, 0.5, "S-", j, "S+", j+1)
    add!(ampo, Delta,   "Sz", j, "Sz", j+1)
  end
  H1 = MPO(ampo, s)


  psi0 = MPS(s, n -> isodd(n) ? "Up" : "Dn")

  sweeps = Sweeps(20)
  maxdim!(sweeps, 3000)
  cutoff!(sweeps, 1e-12)

  energy, psi = dmrg(H0, psi0, sweeps)
  println("DeltaL0_$(DeltaL0)_DeltaMid_$(DeltaL0)_DeltaR0_$(DeltaR0)_Ground state energy = $energy")

  # ------------------------
  # Build H1 gates (after quench)
  # ------------------------
  gates = ITensor[]
  for j in 1:(N - 1)
    s1 = s[j]
    s2 = s[j + 1]

    if j < c
      Delta = DeltaL0
    elseif j > c
      Delta = DeltaR0
    else
      Delta = DeltaR0        # middle after quench
    end

    hj =
      Delta * op("Sz", s1) * op("Sz", s2) +
      0.5 * op("S+", s1) * op("S-", s2) +
      0.5 * op("S-", s1) * op("S+", s2)

    Gj = exp(-im * tau / 2 * hj)
    push!(gates, Gj)
  end
  append!(gates, reverse(gates))


  Time_list=0.0:tau:ttotal

  
  for t in 0.0:tau:ttotal
    compute_and_plot_entanglement(psi,t,DeltaL0,DeltaR0)
    compute_and_plot_entanglement_renyi(psi,t,0.5,DeltaL0,DeltaR0)
    compute_and_plot_entanglement_renyi(psi,t,2,DeltaL0,DeltaR0)
    compute_and_plot_entanglement_renyi(psi,t,4,DeltaL0,DeltaR0)
    compute_and_plot_entanglement_renyi0(psi,t,DeltaL0,DeltaR0)
    compute_and_plot_entanglement_renyi_inf_(psi,t,DeltaL0,DeltaR0)

    t ≈ ttotal && break
    psi = apply(gates, psi; cutoff)
    normalize!(psi)
  end

  #=

  plot_obj = plot(Time_list,SmidL_list ./normL ,label="Left Middle", legend=true,xlabel="t", ylabel="entropy_center_measure", linecolor=:blue,margin=2Plots.mm, size=(800, 800),linewidth = 2,
  legendfontsize = 12,
  tickfontsize = 12,
  guidefontsize = 14)

  plot!(Time_list,SmidR_list ./normR,label="Right middle",linecolor=:red,linewidth = 2)
  plot!(Time_list,SmidC_list ./normC,label="Center",linecolor=:green,linewidth = 2)

  savefig(plot_obj, "entropy_center_measure_N_$(N)_DeltaL0_$(DeltaL0)_DeltaMid_$(DeltaR0)_DeltaR0_$(DeltaR0)_.png")

  




  save_list_to_file(SmidL_list, "entropy_Left_measure_N_$(N)_DeltaL0_$(DeltaL0)_DeltaMid_$(DeltaR0)_DeltaR0_$(DeltaR0)_.csv")
  save_list_to_file(SmidR_list, "entropy_Right_measure_N_$(N)_DeltaL0_$(DeltaL0)_DeltaMid_$(DeltaR0)_DeltaR0_$(DeltaR0)_.csv")
  save_list_to_file(SmidC_list, "entropy_Center_measure_N_$(N)_DeltaL0_$(DeltaL0)_DeltaMid_$(DeltaR0)_DeltaR0_$(DeltaR0)_.csv")


  =#

  println("Quench_values_DeltaL0_$(DeltaL0)_DeltaMid_$(DeltaR0)_DeltaR0_$(DeltaR0)")


end
