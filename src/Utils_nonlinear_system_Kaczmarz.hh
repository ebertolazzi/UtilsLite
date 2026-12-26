/*--------------------------------------------------------------------------*\
 |                                                                          |
 |  Copyright (C) 2025                                                      |
 |                                                                          |
 |         , __                 , __                                        |
 |        /|/  \               /|/  \                                       |
 |         | __/ _   ,_         | __/ _   ,_                                |
 |         |   \|/  /  |  |   | |   \|/  /  |  |   |                        |
 |         |(__/|__/   |_/ \_/|/|(__/|__/   |_/ \_/|/                       |
 |                           /|                   /|                        |
 |                           \|                   \|                        |
 |                                                                          |
 |      Enrico Bertolazzi                                                   |
 |      Dipartimento di Ingegneria Industriale                              |
 |      Università degli Studi di Trento                                    |
 |      email: enrico.bertolazzi@unitn.it                                   |
 |                                                                          |
\*--------------------------------------------------------------------------*/

//
// file: Utils_NonlinearKaczmarz.hh
//

#pragma once

#ifndef UTILS_NONLINEAR_SYSTEM_KACZMARZ_dot_HH
#define UTILS_NONLINEAR_SYSTEM_KACZMARZ_dot_HH

#include <algorithm>
#include <chrono>
#include <cmath>
#include <functional>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "Utils.hh"
#include "Utils_eigen.hh"
#include "Utils_fmt.hh"
#include "Utils_nonlinear_system.hh"

namespace Utils
{

  /*!
   * \brief Nonlinear Kaczmarz solver for systems of nonlinear equations
   *
   * Solves \f$ f(x) = 0 \f$ by projecting, at each iteration, onto the linearization of a single equation
   * (or of a block of equations): given the selected equation \f$ f_i \f$,
   * \f[ x_{k+1} = x_k - \lambda \frac{f_i(x_k)}{\|\nabla f_i(x_k)\|^2} \nabla f_i(x_k) \f]
   * where \f$ \lambda \f$ is the relaxation parameter, optionally refined by an Armijo line search.
   * The equation is chosen according to SelectionStrategy. The system is described by a NonlinearSystem.
   */
  class NonlinearKaczmarz
  {
  public:
    //! Integer (index) type
    using integer      = Eigen::Index;
    //! Real number type
    using real_type    = double;
    //! Dense vector type
    using Vector       = Eigen::Matrix<real_type, Eigen::Dynamic, 1>;
    //! Dense matrix type
    using Matrix       = Eigen::Matrix<real_type, Eigen::Dynamic, Eigen::Dynamic>;
    //! Sparse matrix type
    using SparseMatrix = Eigen::SparseMatrix<real_type>;

    /*!
     * \brief Strategy used to select the equation used at each iteration
     */
    enum SelectionStrategy
    {
      //! Equations are selected cyclically
      CYCLIC,           // Selezione ciclica delle equazioni
      //! Equations are selected at random with uniform probability
      RANDOM_UNIFORM,   // Selezione casuale uniforme
      //! Equations are selected at random with probability proportional to the absolute residual
      RANDOM_WEIGHTED,  // Selezione casuale pesata per residuo
      //! The equation with the largest absolute residual is selected
      GREEDY            // Selezione dell'equazione con residuo massimo
    };

  private:
    // Parametri del metodo
    real_type         m_tolerance          = 1e-8;
    real_type         m_relative_tolerance = 1e-8;  // Tolleranza relativa
    integer           m_max_iterations     = 10000;
    integer           m_max_function_evals = 100000;
    real_type         m_relaxation         = 1;  // Parametro di rilassamento (0 < λ ≤ 2)
    SelectionStrategy m_strategy           = RANDOM_UNIFORM;
    bool              m_use_line_search    = false;  // Usa line search per ottimizzare λ
    real_type         m_line_search_beta   = 0.5;    // Parametro di riduzione per line search
    real_type         m_line_search_c1     = 1e-4;   // Condizione di Armijo
    integer           m_verbose_level      = 1;      // 0=silent, 1=summary, 2=detailed

    // Statistiche
    integer   m_num_iterations     = 0;
    integer   m_num_function_evals = 0;
    integer   m_num_jacobian_evals = 0;
    integer   m_num_line_searches  = 0;
    bool      m_converged          = false;
    real_type m_final_residual     = 0;

    // Generatore casuale
    mutable std::mt19937                              m_random_engine;
    mutable std::uniform_real_distribution<real_type> m_uniform_dist{ 0.0, 1.0 };

    // Cache (per evitare allocazioni ripetute)
    mutable std::vector<real_type> m_residuals;
    mutable Vector                 m_grad_cache;
    mutable Vector                 m_x_new_cache;
    mutable Vector                 m_f_new_cache;

    // Costanti
    static constexpr real_type EPSILON              = 1e-16;
    static constexpr real_type MIN_RELAXATION       = 1e-8;
    static constexpr real_type MAX_RELAXATION       = 2.0;
    static constexpr integer   MAX_LINE_SEARCH_ITER = 10;

  public:
    NonlinearKaczmarz()
    {
      auto     ticks = std::chrono::system_clock::now().time_since_epoch().count();
      unsigned seed  = static_cast<unsigned>( ticks );
      m_random_engine.seed( seed );
    }

    // ========================================================================
    // SETTERS CON VALIDAZIONE
    // ========================================================================

    /*!
     * \brief Set the absolute tolerance on the residual norm
     *
     * \param tol Tolerance (must be positive)
     */
    void set_tolerance( real_type tol )
    {
      Utils::Check( tol > 0, "Tolerance must be positive" );
      m_tolerance = tol;
    }

    /*!
     * \brief Set the tolerance on the residual norm relative to the initial one
     *
     * \param tol Relative tolerance (must be positive)
     */
    void set_relative_tolerance( real_type tol )
    {
      Utils::Check( tol > 0, "Relative tolerance must be positive" );
      m_relative_tolerance = tol;
    }

    /*!
     * \brief Set the maximum number of iterations
     *
     * \param max_iter Maximum number of iterations (must be positive)
     */
    void set_max_iterations( integer max_iter )
    {
      Utils::Check( max_iter > 0, "Max iterations must be positive" );
      m_max_iterations = max_iter;
    }

    /*!
     * \brief Set the maximum number of function evaluations
     *
     * \param max_feval Maximum number of function evaluations (must be positive)
     */
    void set_max_function_evals( integer max_feval )
    {
      Utils::Check( max_feval > 0, "Max function evaluations must be positive" );
      m_max_function_evals = max_feval;
    }

    /*!
     * \brief Set the relaxation parameter \f$ \lambda \f$
     *
     * \param lambda Relaxation parameter, must be in \f$ (0, 2] \f$
     */
    void set_relaxation( real_type lambda )
    {
      Utils::Check( lambda > 0 && lambda <= MAX_RELAXATION, "Relaxation parameter must be in (0, 2]" );
      m_relaxation = lambda;
    }

    /*!
     * \brief Set the equation selection strategy
     *
     * \param s Selection strategy
     */
    void set_strategy( SelectionStrategy s ) { m_strategy = s; }

    /*!
     * \brief Enable or disable the Armijo line search on the relaxation parameter
     *
     * \param use true to enable the line search
     */
    void set_use_line_search( bool use ) { m_use_line_search = use; }

    /*!
     * \brief Set the step reduction factor of the line search
     *
     * \param beta Reduction factor, must be in \f$ (0, 1) \f$
     */
    void set_line_search_beta( real_type beta )
    {
      Utils::Check( beta > 0 && beta < 1, "Beta must be in (0, 1)" );
      m_line_search_beta = beta;
    }

    /*!
     * \brief Set the sufficient decrease constant (Armijo condition) of the line search
     *
     * \param c1 Constant, must be in \f$ (0, 0.5) \f$
     */
    void set_line_search_c1( real_type c1 )
    {
      Utils::Check( c1 > 0 && c1 < 0.5, "c1 must be in (0, 0.5)" );
      m_line_search_c1 = c1;
    }

    /*!
     * \brief Seed the random number generator used by the random selection strategies
     *
     * \param seed Seed value
     */
    void set_random_seed( unsigned seed ) { m_random_engine.seed( seed ); }

    /*!
     * \brief Set the verbosity level
     *
     * \param level 0 = silent, 1 = summary, 2 = detailed
     */
    void set_verbose_level( integer level )
    {
      Utils::Check( level >= 0 && level <= 2, "Verbose level must be 0, 1, or 2" );
      m_verbose_level = level;
    }

    // ========================================================================
    // GETTERS
    // ========================================================================

    /*!
     * \brief Number of iterations of the last solve
     *
     * \return Number of iterations
     */
    integer   get_num_iterations() const { return m_num_iterations; }
    /*!
     * \brief Number of function evaluations of the last solve
     *
     * \return Number of function evaluations
     */
    integer   get_num_function_evals() const { return m_num_function_evals; }
    /*!
     * \brief Number of Jacobian evaluations of the last solve
     *
     * \return Number of Jacobian evaluations
     */
    integer   get_num_jacobian_evals() const { return m_num_jacobian_evals; }
    /*!
     * \brief Number of successful line searches of the last solve
     *
     * \return Number of line searches
     */
    integer   get_num_line_searches() const { return m_num_line_searches; }
    /*!
     * \brief Check if the last solve converged
     *
     * \return true if the last solve converged
     */
    bool      has_converged() const { return m_converged; }
    /*!
     * \brief Residual norm at the end of the last solve
     *
     * \return Euclidean norm of the final residual
     */
    real_type get_final_residual() const { return m_final_residual; }
    /*!
     * \brief Current absolute tolerance
     *
     * \return The absolute tolerance
     */
    real_type get_tolerance() const { return m_tolerance; }
    /*!
     * \brief Current relaxation parameter
     *
     * \return The relaxation parameter \f$ \lambda \f$
     */
    real_type get_relaxation() const { return m_relaxation; }

    // ========================================================================
    // METODI PRIVATI
    // ========================================================================

  private:
    //! Seleziona l'equazione in base alla strategia scelta
    integer select_equation( const Vector & f ) const
    {
      integer m = f.size();

      switch ( m_strategy )
      {
        case CYCLIC: return m_num_iterations % m;

        case RANDOM_UNIFORM:
        {
          std::uniform_int_distribution<integer> dist( 0, m - 1 );
          return dist( m_random_engine );
        }

        case RANDOM_WEIGHTED:
        {
          // Calcola residui assoluti
          m_residuals.resize( m );
          real_type sum_residuals = 0.0;

          for ( integer i = 0; i < m; ++i )
          {
            m_residuals[i] = std::abs( f( i ) );
            sum_residuals += m_residuals[i];
          }

          // Se tutti i residui sono quasi zero, selezione uniforme
          if ( sum_residuals < EPSILON )
          {
            std::uniform_int_distribution<integer> dist( 0, m - 1 );
            return dist( m_random_engine );
          }

          // Normalizza per creare distribuzione di probabilità
          for ( integer i = 0; i < m; ++i ) { m_residuals[i] /= sum_residuals; }

          std::discrete_distribution<integer> dist( m_residuals.begin(), m_residuals.end() );
          return dist( m_random_engine );
        }

        case GREEDY:
        {
          // Trova l'equazione con residuo massimo
          integer   max_idx = 0;
          real_type max_val = std::abs( f( 0 ) );

          for ( integer i = 1; i < m; ++i )
          {
            real_type val = std::abs( f( i ) );
            if ( val > max_val )
            {
              max_val = val;
              max_idx = i;
            }
          }
          return max_idx;
        }

        default: return m_num_iterations % m;
      }
    }

    //! Calcola il gradiente della i-esima equazione (efficiente)
    void compute_gradient( NonlinearSystem & system, const Vector & x, integer eq_idx, Vector & grad )
    {
      integer n = system.num_equations();

      // Alloca Jacobiano solo se necessario
      if ( m_grad_cache.size() != n ) { m_grad_cache.resize( n ); }

      SparseMatrix J( n, n );
      system.jacobian( x, J );
      m_num_jacobian_evals++;

      // Estrai la riga corrispondente all'equazione
      grad = J.row( eq_idx ).transpose();
    }

    //! Line search di Armijo per Kaczmarz
    real_type armijo_line_search(
      NonlinearSystem & system,
      const Vector &    x,
      const Vector &    f,
      real_type         norm_f,
      integer           eq_idx,
      const Vector &    grad,
      real_type         lambda_init )
    {
      integer n = x.size();

      // Preallocazione cache
      if ( m_x_new_cache.size() != n )
      {
        m_x_new_cache.resize( n );
        m_f_new_cache.resize( n );
      }

      real_type fi           = f( eq_idx );
      real_type grad_norm_sq = grad.squaredNorm();

      if ( grad_norm_sq < EPSILON ) return 0.0;

      // Derivata direzionale: ∇f_i(x)·d = -|f_i(x)|²/||∇f_i(x)||²
      real_type directional_derivative = -fi * fi / grad_norm_sq;
      real_type step_direction         = fi / grad_norm_sq;

      real_type lambda = lambda_init;

      for ( integer ls_iter = 0; ls_iter < MAX_LINE_SEARCH_ITER; ++ls_iter )
      {
        // Nuovo punto
        m_x_new_cache.noalias() = x - lambda * step_direction * grad;

        // Valuta funzione
        try
        {
          system.check_if_admissible( m_x_new_cache );
          system.evaluate( m_x_new_cache, m_f_new_cache );
          m_num_function_evals++;

          real_type norm_f_new         = m_f_new_cache.norm();
          real_type actual_reduction   = norm_f - norm_f_new;
          real_type required_reduction = m_line_search_c1 * lambda * directional_derivative;

          if ( actual_reduction >= required_reduction )
          {
            m_num_line_searches++;
            return lambda;
          }
        }
        catch ( ... )
        {
          // Punto non ammissibile, continua con passo ridotto
        }

        // Riduci il passo
        lambda *= m_line_search_beta;

        if ( lambda < MIN_RELAXATION ) break;
      }

      return 0.0;  // Line search fallita
    }

    //! Verifica convergenza
    bool check_convergence( real_type norm_f, real_type initial_norm ) const
    {
      // Convergenza assoluta
      if ( norm_f < m_tolerance ) return true;

      // Convergenza relativa
      if ( initial_norm > EPSILON && norm_f / initial_norm < m_relative_tolerance ) { return true; }

      return false;
    }

    //! Nome della strategia (per output)
    const char * strategy_name( SelectionStrategy s ) const
    {
      switch ( s )
      {
        case CYCLIC: return "Cyclic";
        case RANDOM_UNIFORM: return "Random Uniform";
        case RANDOM_WEIGHTED: return "Random Weighted";
        case GREEDY: return "Greedy";
        default: return "Unknown";
      }
    }

  public:
    // ========================================================================
    // METODO PRINCIPALE DI RISOLUZIONE
    // ========================================================================

    /*!
     * \brief Solve the nonlinear system
     *
     * At each iteration one equation is selected and \c x is updated by the Kaczmarz step.
     * The iteration stops when the residual norm is below the absolute tolerance or below the relative tolerance
     * times the initial residual norm, when the iteration or function evaluation limits are reached, when the average
     * reduction rate shows insufficient progress, or when the system raises an error.
     *
     * \param system The nonlinear system
     * \param x Initial guess on input, final approximation on output
     * \return true if the method converged
     */
    bool solve( NonlinearSystem & system, Vector & x )
    {
      integer n = system.num_equations();

      Utils::Check( n > 0, "System must have at least one equation" );
      Utils::Check( x.size() == n, "Initial guess size mismatch" );

      Vector f( n );
      Vector grad( n );

      // Reset statistiche
      m_num_iterations     = 0;
      m_num_function_evals = 0;
      m_num_jacobian_evals = 0;
      m_num_line_searches  = 0;
      m_converged          = false;

      // Valuta funzione iniziale
      try
      {
        system.check_if_admissible( x );
        system.evaluate( x, f );
        m_num_function_evals++;
      }
      catch ( const std::exception & e )
      {
        if ( m_verbose_level > 0 )
        {
          fmt::print( fmt::fg( fmt::color::red ), "✗ Initial point not admissible: {}\n", e.what() );
        }
        return false;
      }

      real_type norm_f       = f.norm();
      real_type initial_norm = norm_f;

      if ( m_verbose_level > 0 )
      {
        fmt::print(
          fmt::fg( fmt::color::light_blue ),
          "═══════════════════════════════════════════════════════════════════\n" );
        fmt::print( fmt::fg( fmt::color::light_blue ), "Starting Nonlinear Kaczmarz\n" );
        fmt::print( "Initial residual: {:.6e}\n", initial_norm );
        fmt::print( "Strategy: {}\n", strategy_name( m_strategy ) );
        if ( m_use_line_search ) fmt::print( "Line search: Enabled\n" );
        fmt::print(
          fmt::fg( fmt::color::light_blue ),
          "═══════════════════════════════════════════════════════════════════\n" );
      }

      // Iterazioni principali
      for ( m_num_iterations = 0; m_num_iterations < m_max_iterations && m_num_function_evals < m_max_function_evals;
            ++m_num_iterations )
      {
        // Check convergenza
        if ( check_convergence( norm_f, initial_norm ) )
        {
          m_converged      = true;
          m_final_residual = norm_f;

          if ( m_verbose_level > 0 )
          {
            fmt::print( fmt::fg( fmt::color::green ), "✓ Converged below tolerance ({:.2e})\n", m_tolerance );
            print_summary( initial_norm, norm_f );
          }
          return true;
        }

        // Stampa progresso (simile a NewtonDumped)
        if ( m_verbose_level == 2 )
        {
          real_type reduction = initial_norm > EPSILON ? initial_norm / norm_f : 1.0;
          fmt::print(
            fmt::fg( fmt::color::light_blue ),
            "[{:5}] ‖f‖ = {:.2e}",
            std::format( "{}", m_num_iterations + 1 ),
            norm_f );
          fmt::print( ", reduction = {:.3e}\n", reduction );
        }

        // Seleziona equazione
        integer eq_idx = select_equation( f );

        // Calcola gradiente dell'equazione selezionata
        compute_gradient( system, x, eq_idx, grad );

        real_type grad_norm_sq = grad.squaredNorm();

        // Skip se gradiente troppo piccolo
        if ( grad_norm_sq < EPSILON )
        {
          if ( m_verbose_level > 1 )
          {
            fmt::print(
              fmt::fg( fmt::color::yellow ),
              "  ⚠ Near-zero gradient at iteration {}, skipping\n",
              m_num_iterations );
          }
          continue;
        }

        // Calcola passo di Kaczmarz
        real_type fi     = f( eq_idx );
        real_type lambda = m_relaxation;

        // Applica line search se richiesto
        if ( m_use_line_search )
        {
          if ( m_verbose_level == 2 )
          {
            fmt::print( fmt::fg( fmt::color::yellow ), "  Line search: λ₀={:.3f}\n", lambda );
          }
          lambda = armijo_line_search( system, x, f, norm_f, eq_idx, grad, m_relaxation );
          if ( lambda <= 0.0 )
          {
            if ( m_verbose_level > 1 ) { fmt::print( fmt::fg( fmt::color::red ), "  ✗ Line search failed\n" ); }
            lambda = m_relaxation;  // Fallback
          }
          else if ( m_verbose_level == 2 )
          {
            fmt::print( fmt::fg( fmt::color::green ), "  ✓ Line search: λ={:.3f}\n", lambda );
          }
        }

        // Aggiorna la soluzione: x_{k+1} = x_k - λ * (f_i / ||∇f_i||²) * ∇f_i
        x.noalias() -= lambda * ( fi / grad_norm_sq ) * grad;

        // Rivaluta funzione
        try
        {
          system.check_if_admissible( x );
          system.evaluate( x, f );
          m_num_function_evals++;
          norm_f = f.norm();
        }
        catch ( const std::exception & e )
        {
          if ( m_verbose_level > 0 )
          {
            fmt::print( fmt::fg( fmt::color::red ), "✗ Error at iteration {}: {}\n", m_num_iterations, e.what() );
          }
          m_final_residual = norm_f;
          return false;
        }

        // Criterio di arresto per progresso insufficiente
        if ( m_num_iterations > 100 && m_num_iterations % 100 == 0 )
        {
          real_type avg_reduction = std::pow( norm_f / initial_norm, 1.0 / static_cast<real_type>( m_num_iterations ) );
          if ( avg_reduction > 0.9995 )
          {
            if ( m_verbose_level > 0 )
            {
              fmt::print(
                fmt::fg( fmt::color::yellow ),
                "⚠ Stopping: insufficient progress (avg reduction: {:.4f})\n",
                avg_reduction );
            }
            break;
          }
        }
      }

      m_final_residual = norm_f;

      if ( m_verbose_level > 0 )
      {
        if ( m_num_iterations >= m_max_iterations )
        {
          fmt::print( fmt::fg( fmt::color::yellow ), "⚠ Max iterations ({}) reached\n", m_max_iterations );
        }
        else if ( m_num_function_evals >= m_max_function_evals )
        {
          fmt::print(
            fmt::fg( fmt::color::yellow ),
            "⚠ Max function evaluations ({}) reached\n",
            m_max_function_evals );
        }
        print_summary( initial_norm, norm_f );
      }

      return m_converged;
    }

    // ========================================================================
    // VARIANTE BLOCK KACZMARZ
    // ========================================================================

    /*!
     * \brief Solve the nonlinear system with the block Kaczmarz variant
     *
     * At each iteration a block of equations is selected and the Kaczmarz step is applied
     * to each equation of the block, using the Jacobian evaluated at the current point and the residuals
     * evaluated at the beginning of the iteration. The line search is not used.
     *
     * \param system The nonlinear system
     * \param x Initial guess on input, final approximation on output
     * \param block_size Number of equations in the block (must be in \f$ [1, n] \f$)
     * \return true if the method converged
     */
    bool solve_block( NonlinearSystem & system, Vector & x, integer block_size = 5 )
    {
      integer n = system.num_equations();

      Utils::Check( n > 0, "System must have at least one equation" );
      Utils::Check( x.size() == n, "Initial guess size mismatch" );
      Utils::Check( block_size > 0 && block_size <= n, "Block size must be in [1, n]" );

      Vector f( n );
      Vector grad( n );

      // Reset statistiche
      m_num_iterations     = 0;
      m_num_function_evals = 0;
      m_num_jacobian_evals = 0;
      m_converged          = false;

      // Valuta funzione iniziale
      try
      {
        system.check_if_admissible( x );
        system.evaluate( x, f );
      }
      catch ( const std::exception & e )
      {
        if ( m_verbose_level > 0 )
        {
          fmt::print( fmt::fg( fmt::color::red ), "✗ Initial point not admissible: {}\n", e.what() );
        }
        return false;
      }

      m_num_function_evals++;
      real_type norm_f       = f.norm();
      real_type initial_norm = norm_f;

      if ( m_verbose_level > 0 )
      {
        fmt::print(
          fmt::fg( fmt::color::light_blue ),
          "══════════════════════════════════════════════════════════"
          "═════════\n" );
        fmt::print( fmt::fg( fmt::color::light_blue ), "Starting Block Kaczmarz (block_size={})\n", block_size );
        fmt::print( "Initial residual: {:.6e}\n", initial_norm );
        fmt::print( "Strategy: {}\n", strategy_name( m_strategy ) );
        fmt::print(
          fmt::fg( fmt::color::light_blue ),
          "══════════════════════════════════════════════════════════"
          "═════════\n" );
      }

      for ( m_num_iterations = 0; m_num_iterations < m_max_iterations; ++m_num_iterations )
      {
        if ( check_convergence( norm_f, initial_norm ) )
        {
          m_converged      = true;
          m_final_residual = norm_f;

          if ( m_verbose_level > 0 )
          {
            fmt::print( fmt::fg( fmt::color::green ), "✓ Converged below tolerance ({:.2e})\n", m_tolerance );
            print_summary_block( initial_norm, norm_f );
          }
          return true;
        }

        // Stampa progresso
        if ( m_verbose_level == 2 )
        {
          real_type reduction = initial_norm > EPSILON ? initial_norm / norm_f : 1.0;
          fmt::print(
            fmt::fg( fmt::color::light_blue ),
            "[{:5}] ‖f‖ = {:.2e}",
            std::format( "{}", m_num_iterations + 1 ),
            norm_f );
          fmt::print( ", reduction = {:.3e}\n", reduction );
        }

        // Seleziona blocco di equazioni
        std::vector<integer> block_indices = select_block( f, n, block_size );

        // Per ogni equazione nel blocco, applica Kaczmarz
        for ( integer eq_idx : block_indices )
        {
          compute_gradient( system, x, eq_idx, grad );
          real_type grad_norm_sq = grad.squaredNorm();

          if ( grad_norm_sq > EPSILON )
          {
            real_type fi = f( eq_idx );
            x.noalias() -= m_relaxation * ( fi / grad_norm_sq ) * grad;
          }
        }

        // Rivaluta funzione dopo il blocco
        try
        {
          system.check_if_admissible( x );
          system.evaluate( x, f );
        }
        catch ( const std::exception & e )
        {
          if ( m_verbose_level > 0 )
          {
            fmt::print( fmt::fg( fmt::color::red ), "✗ Error at iteration {}: {}\n", m_num_iterations, e.what() );
          }
          m_final_residual = norm_f;
          return false;
        }

        m_num_function_evals++;
        norm_f = f.norm();
      }

      m_final_residual = norm_f;

      if ( m_verbose_level > 0 )
      {
        if ( m_num_iterations >= m_max_iterations )
        {
          fmt::print( fmt::fg( fmt::color::yellow ), "⚠ Max iterations ({}) reached\n", m_max_iterations );
        }
        print_summary_block( initial_norm, norm_f );
      }

      return false;
    }

  private:
    //! Seleziona un blocco di equazioni
    std::vector<integer> select_block( const Vector & f, integer n, integer block_size ) const
    {
      std::vector<integer> block_indices;
      block_indices.reserve( block_size );

      switch ( m_strategy )
      {
        case RANDOM_UNIFORM:
        {
          std::uniform_int_distribution<integer> dist( 0, n - 1 );
          for ( integer i = 0; i < block_size; ++i ) { block_indices.push_back( dist( m_random_engine ) ); }
          break;
        }

        case CYCLIC:
        {
          integer start = ( m_num_iterations * block_size ) % n;
          for ( integer i = 0; i < block_size; ++i ) { block_indices.push_back( ( start + i ) % n ); }
          break;
        }

        case GREEDY:
        case RANDOM_WEIGHTED:
        {
          // Seleziona equazioni con residuo massimo
          m_residuals.resize( n );
          std::vector<integer> sorted_indices( n );

          for ( integer i = 0; i < n; ++i )
          {
            m_residuals[i]    = std::abs( f( i ) );
            sorted_indices[i] = i;
          }

          // Ordina parzialmente per trovare i primi block_size elementi
          std::partial_sort(
            sorted_indices.begin(),
            sorted_indices.begin() + block_size,
            sorted_indices.end(),
            [this]( integer i, integer j ) { return m_residuals[i] > m_residuals[j]; } );

          for ( integer i = 0; i < block_size; ++i ) { block_indices.push_back( sorted_indices[i] ); }
          break;
        }
      }

      return block_indices;
    }

    //! Stampa riepilogo per il metodo standard
    void print_summary( real_type initial_norm, real_type final_norm ) const
    {
      if ( m_verbose_level == 0 ) return;

      fmt::print(
        fmt::fg( fmt::color::light_blue ),
        "════════════════════════════════════════════════════════════"
        "═══════\n" );
      fmt::print( "Nonlinear Kaczmarz - Summary\n" );
      fmt::print(
        fmt::fg( fmt::color::light_blue ),
        "════════════════════════════════════════════════════════════"
        "═══════\n" );

      if ( m_converged ) { fmt::print( fmt::fg( fmt::color::green ), "Status:             ✓ CONVERGED\n" ); }
      else
      {
        fmt::print( fmt::fg( fmt::color::red ), "Status:             ✗ NOT CONVERGED\n" );
      }

      fmt::print( "Iterations:         {}\n", m_num_iterations );
      fmt::print( "Function evals:     {}\n", m_num_function_evals );
      fmt::print( "Jacobian evals:     {}\n", m_num_jacobian_evals );
      if ( m_use_line_search ) { fmt::print( "Line searches:      {}\n", m_num_line_searches ); }
      fmt::print( "Strategy:           {}\n", strategy_name( m_strategy ) );
      fmt::print( "Relaxation:         {:.3f}\n", m_relaxation );
      fmt::print( "Initial residual:   {:.6e}\n", initial_norm );
      fmt::print( "Final residual:     {:.6e}\n", final_norm );

      if ( initial_norm > EPSILON )
      {
        real_type reduction = initial_norm / final_norm;
        fmt::print( "Residual reduction: {:.3e} ({:.1f}%)\n", reduction, ( 1.0 - final_norm / initial_norm ) * 100.0 );
      }

      fmt::print(
        fmt::fg( fmt::color::light_blue ),
        "════════════════════════════════════════════════════════════"
        "═══════\n\n" );
    }

    //! Stampa riepilogo per il metodo block
    void print_summary_block( real_type initial_norm, real_type final_norm ) const
    {
      if ( m_verbose_level == 0 ) return;

      fmt::print(
        fmt::fg( fmt::color::light_blue ),
        "════════════════════════════════════════════════════════════"
        "═══════\n" );
      fmt::print( "Block Kaczmarz - Summary\n" );
      fmt::print(
        fmt::fg( fmt::color::light_blue ),
        "════════════════════════════════════════════════════════════"
        "═══════\n" );

      if ( m_converged ) { fmt::print( fmt::fg( fmt::color::green ), "Status:             ✓ CONVERGED\n" ); }
      else
      {
        fmt::print( fmt::fg( fmt::color::red ), "Status:             ✗ NOT CONVERGED\n" );
      }

      fmt::print( "Iterations:         {}\n", m_num_iterations );
      fmt::print( "Function evals:     {}\n", m_num_function_evals );
      fmt::print( "Jacobian evals:     {}\n", m_num_jacobian_evals );
      fmt::print( "Strategy:           {}\n", strategy_name( m_strategy ) );
      fmt::print( "Relaxation:         {:.3f}\n", m_relaxation );
      fmt::print( "Initial residual:   {:.6e}\n", initial_norm );
      fmt::print( "Final residual:     {:.6e}\n", final_norm );

      if ( initial_norm > EPSILON )
      {
        real_type reduction = initial_norm / final_norm;
        fmt::print( "Residual reduction: {:.3e} ({:.1f}%)\n", reduction, ( 1.0 - final_norm / initial_norm ) * 100.0 );
      }

      fmt::print(
        fmt::fg( fmt::color::light_blue ),
        "════════════════════════════════════════════════════════════"
        "═══════\n\n" );
    }
  };

}  // namespace Utils

#endif
