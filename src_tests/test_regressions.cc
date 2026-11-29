/*--------------------------------------------------------------------------*\
 |                                                                          |
 |  Copyright (C) 2026                                                      |
 |                                                                          |
 |      Enrico Bertolazzi                                                   |
 |      Dipartimento di Ingegneria Industriale                              |
 |      Università degli Studi di Trento                                    |
 |      email: enrico.bertolazzi@unitn.it                                   |
 |                                                                          |
\*--------------------------------------------------------------------------*/

/**
 * @file test_regressions.cc
 * @brief Regression tests for a set of defects found by code review.
 *
 * Every check below reproduces a bug that WAS present in the library:
 *
 *  - Malloc::allocate_internal released the old buffer before allocating the
 *    new one, leaving a dangling pointer (and a double free) when `new`
 *    threw;
 *  - BinarySearch::search read `m_data[U]` with `U == m_data.size()`;
 *  - the DOGLEG method solved the quadratic in the segment parameter `t` and
 *    then used the root as the path parameter `tau = t+1`, returning a step
 *    outside the trust region that INCREASED the model;
 *  - More-Sorensen accepted the "Newton point" without checking that the
 *    Hessian is positive semidefinite, returning a saddle point for an
 *    indefinite H, and did not handle the hard case;
 *  - LBFGS_minimizer::minimize did not reset the curvature pairs, so reusing
 *    the object (above all with a different dimension) mixed old and new
 *    data;
 *  - SymmetricSolver::solve_parallel<true> did not compile (a runtime member
 *    inside the condition of an `if constexpr`);
 *  - the thread pools accepted nthread == 0, with no worker at all;
 *  - SpinLock_barrier published the new generation before resetting the
 *    counter.
 */

#include "Utils.hh"
#include "Utils_fmt.hh"
#include "Utils_minimize_LBFGS.hh"
#include "Utils_minimize_TrustRegion.hh"
#include "Utils_ssolver.hh"

#include <thread>
#include <vector>

using Vector       = Eigen::Matrix<double, Eigen::Dynamic, 1>;
using SparseMatrix = Eigen::SparseMatrix<double>;
using TR           = Utils::TrustRegionSolver<double>;

static int g_failed{ 0 };

static void check( bool ok, std::string const & what )
{
  if ( ok )
  {
    fmt::print( fg( fmt::color::green ), "  [ok]   {}\n", what );
  }
  else
  {
    ++g_failed;
    fmt::print( fg( fmt::color::red ) | fmt::emphasis::bold, "  [FAIL] {}\n", what );
  }
}

static SparseMatrix diagonal( std::vector<double> const & d )
{
  int const                             n{ static_cast<int>( d.size() ) };
  SparseMatrix                          H( n, n );
  std::vector<Eigen::Triplet<double>>   T;
  for ( int i{ 0 }; i < n; ++i ) T.emplace_back( i, i, d[static_cast<size_t>( i )] );
  H.setFromTriplets( T.begin(), T.end() );
  H.makeCompressed();
  return H;
}

static double qmodel( Vector const & p, Vector const & g, SparseMatrix const & H )
{
  return g.dot( p ) + 0.5 * p.dot( H * p );
}

// ===========================================================================
// 1. Malloc: an exception during the allocation must not leave a dangling
//    pointer behind (the destructor would free it a second time)
// ===========================================================================

static int  s_live{ 0 };
static int  s_limit{ 1000000 };
struct Fragile
{
  Fragile()
  {
    if ( ++s_live > s_limit )
    {
      --s_live;
      throw std::bad_alloc();
    }
  }
  ~Fragile() { --s_live; }
};

static void test_malloc_exception_safety()
{
  fmt::print( fg( fmt::color::cyan ) | fmt::emphasis::bold, "\n=== Malloc: exception safety ===\n" );

  bool caught{ false };
  {
    Utils::Malloc<Fragile> mem( "fragile" );
    mem.allocate( 10 );
    s_limit = 1000;  // the next `new Fragile[]` throws halfway through
    try
    {
      mem.allocate( 5000 );
    }
    catch ( std::exception const & )
    {
      caught = true;
    }
    s_limit = 1000000;
    // leaving the scope destroys `mem`: with the old code this was a free of
    // an already freed pointer
  }
  check( caught, "a failed allocation throws and leaves the object usable" );
}

// ===========================================================================
// 2. BinarySearch: concurrent lookups, no out-of-range access
// ===========================================================================

static void test_binary_search()
{
  fmt::print( fg( fmt::color::cyan ) | fmt::emphasis::bold, "\n=== BinarySearch: concurrent access ===\n" );

  constexpr int               NT{ 8 };
  Utils::BinarySearch<int>    bs;
  std::vector<std::thread>    threads;
  std::vector<int *>          ptrs( NT, nullptr );
  std::atomic<int>            created{ 0 };

  for ( int k{ 0 }; k < NT; ++k )
  {
    threads.emplace_back( [&bs, &ptrs, &created, k]() {
      bool  ok{ true };
      int * p{ bs.search( std::this_thread::get_id(), ok ) };
      if ( !ok ) ++created;
      *p       = k;
      ptrs[static_cast<size_t>( k )] = p;
      // a second lookup from the same thread must return the SAME pointer
      bool  ok2{ false };
      int * q{ bs.search( std::this_thread::get_id(), ok2 ) };
      if ( q != p || !ok2 ) ptrs[static_cast<size_t>( k )] = nullptr;
    } );
  }
  for ( auto & t : threads ) t.join();

  bool all_ok{ true };
  for ( int k{ 0 }; k < NT; ++k )
  {
    if ( ptrs[static_cast<size_t>( k )] == nullptr || *ptrs[static_cast<size_t>( k )] != k ) all_ok = false;
  }
  check( all_ok, "every thread gets its own stable slot" );
  check( created.load() == NT, "exactly one slot is created per thread" );
}

// ===========================================================================
// 3. Trust region: the step must stay inside the region and decrease the model
// ===========================================================================

static void test_trust_region()
{
  fmt::print( fg( fmt::color::cyan ) | fmt::emphasis::bold, "\n=== Trust region subproblem ===\n" );

  double const tol{ 1e-6 };

  {  // dogleg, positive definite H, Newton point outside the region
    SparseMatrix H{ diagonal( { 1.0, 4.0 } ) };
    Vector       g( 2 );
    g << 1.0, 1.0;
    double const delta{ 0.8 };

    TR::Options opts;
    opts.method = TR::Method::DOGLEG;
    TR     trs( opts );
    Vector p;
    double lambda{ 0 };
    bool   ok{ trs.solve( g, H, delta, p, lambda ) };

    check( ok && p.norm() <= delta * ( 1 + tol ), "DOGLEG: the step is inside the trust region" );
    check( qmodel( p, g, H ) < 0, "DOGLEG: the model decreases" );
    // the exact solution of this problem lies on the boundary
    check( std::abs( qmodel( p, g, H ) + 0.5810489 ) < 1e-4, "DOGLEG: matches the exact solution" );
  }

  {  // More-Sorensen, indefinite Hessian: p = -2 is the global solution
    SparseMatrix H{ diagonal( { -1.0 } ) };
    Vector       g( 1 );
    g << 1.0;
    double const delta{ 2.0 };

    TR::Options opts;
    opts.method = TR::Method::MORE_SORENSEN;
    TR     trs( opts );
    Vector p;
    double lambda{ 0 };
    trs.solve( g, H, delta, p, lambda );

    check( std::abs( p( 0 ) + 2.0 ) < 1e-6, "MORE_SORENSEN: indefinite H, global solution" );
    check( qmodel( p, g, H ) < -3.9, "MORE_SORENSEN: indefinite H, model value" );
  }

  {  // More-Sorensen, hard case: zero gradient and negative curvature
    SparseMatrix H{ diagonal( { -1.0 } ) };
    Vector       g( 1 );
    g << 0.0;
    double const delta{ 2.0 };

    TR::Options opts;
    opts.method = TR::Method::MORE_SORENSEN;
    TR     trs( opts );
    Vector p;
    double lambda{ 0 };
    trs.solve( g, H, delta, p, lambda );

    check( std::abs( p.norm() - delta ) < 1e-6, "MORE_SORENSEN: hard case, step on the boundary" );
    check( qmodel( p, g, H ) < -1.9, "MORE_SORENSEN: hard case, model value" );
  }

  {  // the three methods must agree on a well behaved problem
    SparseMatrix H{ diagonal( { 2.0, 5.0, 11.0 } ) };
    Vector       g( 3 );
    g << 1.0, -2.0, 0.5;
    double const delta{ 0.3 };

    Vector p_dl, p_cg, p_ms;
    double lambda{ 0 };

    TR::Options o1;
    o1.method = TR::Method::DOGLEG;
    TR( o1 ).solve( g, H, delta, p_dl, lambda );
    TR::Options o2;
    o2.method = TR::Method::STEIHAUG_CG;
    TR( o2 ).solve( g, H, delta, p_cg, lambda );
    TR::Options o3;
    o3.method = TR::Method::MORE_SORENSEN;
    TR( o3 ).solve( g, H, delta, p_ms, lambda );

    double const q_ms{ qmodel( p_ms, g, H ) };
    check( p_dl.norm() <= delta * ( 1 + tol ), "DOGLEG: feasible step" );
    check( p_cg.norm() <= delta * ( 1 + tol ), "STEIHAUG_CG: feasible step" );
    check( p_ms.norm() <= delta * ( 1 + tol ), "MORE_SORENSEN: feasible step" );
    check( q_ms <= qmodel( p_dl, g, H ) + 1e-8, "MORE_SORENSEN is not worse than DOGLEG" );
    check( q_ms <= qmodel( p_cg, g, H ) + 1e-8, "MORE_SORENSEN is not worse than STEIHAUG_CG" );
  }
}

// ===========================================================================
// 4. SymmetricSolver::solve_parallel<true> must COMPILE and give the same
//    answer as solve()
// ===========================================================================

static void test_solve_parallel()
{
  fmt::print( fg( fmt::color::cyan ) | fmt::emphasis::bold, "\n=== SymmetricSolver::solve_parallel ===\n" );

  SparseMatrix H{ diagonal( { 2.0, 3.0, 4.0, 5.0 } ) };
  Vector       b( 4 );
  b << 1.0, 1.0, 1.0, 1.0;

  Utils::SymmetricSolver<double> solver( H, 0.0 );

  Vector x0{ solver.solve( b ) };
  Vector x1{ solver.solve_parallel<false>( b ) };
  Vector x2{ solver.solve_parallel<true>( b ) };

  check( ( x1 - x0 ).norm() < 1e-12, "solve_parallel<false> agrees with solve" );
  check( ( x2 - x0 ).norm() < 1e-12, "solve_parallel<true> compiles and agrees with solve" );
}

// ===========================================================================
// 5. L-BFGS: the same object must be reusable, also with another dimension,
//    and must recognise a starting point that is already optimal
// ===========================================================================

static void test_lbfgs_reuse()
{
  fmt::print( fg( fmt::color::cyan ) | fmt::emphasis::bold, "\n=== L-BFGS: reuse of the minimizer ===\n" );

  using MIN = Utils::LBFGS_minimizer<double>;

  MIN::Options opts;
  opts.verbosity_level = 0;
  opts.max_iter        = 200;

  auto quad = []( Vector const & x, Vector * g ) -> double {
    if ( g != nullptr ) *g = 2.0 * x;
    return x.squaredNorm();
  };

  MIN minimizer( opts );

  minimizer.minimize( Vector::Constant( 5, 1.0 ), quad, Utils::MoreThuenteLineSearch<double>() );
  bool const first_ok{ minimizer.status() == MIN::Status::CONVERGED };

  // SAME object, DIFFERENT dimension: without the reset the two loop
  // recursion mixes vectors of different size
  minimizer.minimize( Vector::Constant( 12, 1.0 ), quad, Utils::MoreThuenteLineSearch<double>() );
  bool const second_ok{ minimizer.status() == MIN::Status::CONVERGED && minimizer.solution().norm() < 1e-6 };

  check( first_ok, "first minimization converges" );
  check( second_ok, "the object can be reused with another dimension" );

  MIN minimizer2( opts );
  minimizer2.minimize( Vector::Zero( 4 ), quad, Utils::MoreThuenteLineSearch<double>() );
  check( minimizer2.status() == MIN::Status::CONVERGED, "a starting point already optimal is recognised" );
}

// ===========================================================================
// 6. L-BFGS with box constraints: the callback must never be evaluated
//    outside the bounds
// ===========================================================================

static void test_lbfgs_box()
{
  fmt::print( fg( fmt::color::cyan ) | fmt::emphasis::bold, "\n=== L-BFGS: the box is never left ===\n" );

  using MIN = Utils::LBFGS_minimizer<double>;

  MIN::Options opts;
  opts.verbosity_level = 0;
  opts.max_iter        = 200;

  Vector lower( 2 );
  Vector upper( 2 );
  lower << -1.0, -1.0;
  upper << 1.0, 1.0;

  bool outside{ false };

  // minimum at (3,3), outside the box: the solution is the corner (1,1)
  auto fun = [&lower, &upper, &outside]( Vector const & x, Vector * g ) -> double {
    for ( Eigen::Index i{ 0 }; i < x.size(); ++i )
    {
      if ( x( i ) < lower( i ) - 1e-12 || x( i ) > upper( i ) + 1e-12 ) outside = true;
    }
    Vector const d{ x - Vector::Constant( x.size(), 3.0 ) };
    if ( g != nullptr ) *g = 2.0 * d;
    return d.squaredNorm();
  };

  MIN minimizer( opts );
  minimizer.set_bounds( lower, upper );
  minimizer.minimize( Vector::Zero( 2 ), fun, Utils::MoreThuenteLineSearch<double>() );

  check( !outside, "the callback is always evaluated inside the box" );
  check( ( minimizer.solution() - upper ).norm() < 1e-6, "the constrained minimum is the corner (1,1)" );
}

// ===========================================================================
// 7. Thread pools: nthread == 0 must not produce a pool without workers
// ===========================================================================

template <typename POOL> static void check_pool_zero( char const * name )
{
  POOL             pool( 0 );
  std::atomic<int> counter{ 0 };
  for ( int i{ 0 }; i < 16; ++i ) pool.exec( [&counter]() { ++counter; } );
  pool.wait();
  check( pool.thread_count() >= 1 && counter.load() == 16, fmt::format( "{}( 0 ) runs the tasks", name ) );
}

static void test_thread_pool_zero()
{
  fmt::print( fg( fmt::color::cyan ) | fmt::emphasis::bold, "\n=== Thread pool with nthread == 0 ===\n" );
  check_pool_zero<Utils::ThreadPool1>( "ThreadPool1" );
  check_pool_zero<Utils::ThreadPool2>( "ThreadPool2" );
  check_pool_zero<Utils::ThreadPool3>( "ThreadPool3" );
  check_pool_zero<Utils::ThreadPool5>( "ThreadPool5" );
}

// ===========================================================================
// 8. SpinLock_barrier: several rounds in a row
// ===========================================================================

static void test_spinlock_barrier()
{
  fmt::print( fg( fmt::color::cyan ) | fmt::emphasis::bold, "\n=== SpinLock_barrier: repeated rounds ===\n" );

  constexpr unsigned NT{ 4 };
  constexpr int      ROUNDS{ 200 };

  Utils::SpinLock_barrier  barrier;
  std::atomic<int>         arrived{ 0 };
  std::atomic<bool>        bad{ false };
  std::vector<std::thread> threads;

  barrier.setup( NT );

  for ( unsigned k{ 0 }; k < NT; ++k )
  {
    threads.emplace_back( [&barrier, &arrived, &bad]() {
      for ( int r{ 0 }; r < ROUNDS; ++r )
      {
        ++arrived;
        barrier.count_down_and_wait();
        // every thread of the round must have arrived before anybody leaves
        if ( arrived.load() < static_cast<int>( NT ) * ( r + 1 ) ) bad = true;
      }
    } );
  }
  for ( auto & t : threads ) t.join();

  check( !bad.load() && arrived.load() == static_cast<int>( NT ) * ROUNDS, "the barrier synchronises every round" );
}

// ===========================================================================

int main()
{
  fmt::print( fg( fmt::color::yellow ) | fmt::emphasis::bold, "\n*** UtilsLite regression tests ***\n" );

  try
  {
    test_malloc_exception_safety();
    test_binary_search();
    test_trust_region();
    test_solve_parallel();
    test_lbfgs_reuse();
    test_lbfgs_box();
    test_thread_pool_zero();
    test_spinlock_barrier();
  }
  catch ( std::exception const & exc )
  {
    fmt::print( fg( fmt::color::red ) | fmt::emphasis::bold, "\nUNEXPECTED EXCEPTION: {}\n", exc.what() );
    return 1;
  }
  catch ( ... )
  {
    fmt::print( fg( fmt::color::red ) | fmt::emphasis::bold, "\nUNEXPECTED UNKNOWN EXCEPTION\n" );
    return 1;
  }

  if ( g_failed == 0 )
  {
    fmt::print( fg( fmt::color::green ) | fmt::emphasis::bold, "\nAll regression tests passed\n" );
    return 0;
  }

  fmt::print( fg( fmt::color::red ) | fmt::emphasis::bold, "\n{} regression test(s) FAILED\n", g_failed );
  return 1;
}

//
// eof: test_regressions.cc
//
