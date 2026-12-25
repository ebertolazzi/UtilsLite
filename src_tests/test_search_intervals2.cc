/*--------------------------------------------------------------------------*\
 |                                                                          |
 |  Copyright (C) 2017                                                      |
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

///
/// @file test_search_intervals2.cc
/// @brief Pass/fail tests of Utils::SearchInterval against a brute-force oracle.
///
/// test_search_intervals.cc compares SearchInterval with Utils::search_interval and
/// measures speed. This file checks SearchInterval against its own documented
/// contract. Every group runs; the program exits with status 1 if any check failed.
/// Groups:
///
/// - interval index against a linear-scan oracle (random, clustered and duplicated
///   nodes; sizes below and far above the table size);
/// - boundary rules for open and closed curves, wrapping of the query point;
/// - errors on NaN/Inf queries, too few nodes, a degenerate (relative tolerance) or
///   unrepresentable range;
/// - must_reset() and setup() after the data change;
/// - concurrent find(), alone and racing with must_reset(). The data do not change
///   (the contract forbids it during find()), so every rebuilt table is identical:
///   this group checks that results stay right and, run under ThreadSanitizer, that
///   there is no data race. It cannot tell a correct seqlock from a broken one;
///   test_reset() checks that must_reset() takes effect;
/// - other template arguments (`float`, `long long`).
///

#include "Utils.hh"
#include "Utils_search_intervals2.hh"

#include <atomic>
#include <bit>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <format>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace
{
  int g_failures = 0;  ///< Number of failed checks.

  ///
  /// @brief Records a check; prints the first 20 failures.
  ///
  /// @param ok   Result of the check.
  /// @param what Description printed on failure.
  ///
  void check( bool ok, std::string const & what )
  {
    if ( !ok )
    {
      ++g_failures;
      if ( g_failures <= 20 ) std::cout << "  FAIL: " << what << '\n';
    }
  }

  ///
  /// @brief Expected result of SearchInterval::find(), computed by linear scan.
  ///
  /// Implements the documented contract directly: wrap a closed curve, extrapolate an
  /// open one on the first/last non-degenerate interval, otherwise return the largest
  /// i with X[i] <= x < X[i+1] (the last non-degenerate interval when x == X[n-1]).
  /// compare_all() also checks the result without the oracle, so the wrapping formula
  /// shared with the implementation is not the only reference.
  ///
  /// @param X      Sorted nodes.
  /// @param x      Query point.
  /// @param closed `true` for a periodic curve.
  /// @return       Expected interval index and (possibly wrapped) query point.
  ///
  template <typename R, typename I>
  std::pair<I, R> oracle( std::vector<R> const & X, R x, bool closed )
  {
    I const n    = static_cast<I>( X.size() );
    R const xmin = X.front();
    R const xmax = X.back();

    auto first_nondeg = [&] {
      for ( I i = 0; i < n - 1; ++i )
        if ( X[i] < X[i + 1] ) return i;
      return I( -1 );
    };
    auto last_nondeg = [&] {
      for ( I i = n - 2; i >= 0; --i )
        if ( X[i] < X[i + 1] ) return i;
      return I( -1 );
    };

    if ( x < xmin || x > xmax )
    {
      if ( !closed ) return { x < xmin ? first_nondeg() : last_nondeg(), x };
      R t = std::fmod( x - xmin, xmax - xmin );
      if ( t < 0 ) t += xmax - xmin;
      x = std::min( xmin + t, xmax );  // documented: the wrapped point stays in range
    }
    for ( I i = n - 2; i >= 0; --i )
      if ( X[i] <= x && x < X[i + 1] ) return { i, x };
    return { last_nondeg(), x };  // x == X[n-1]
  }

  ///
  /// @brief Query points that stress every branch.
  ///
  /// @param X        Sorted nodes.
  /// @param gen      Random generator.
  /// @param n_random Number of random points inside the range (a quarter as many
  ///                 are added outside it).
  /// @return         Nodes, their floating-point neighbours, midpoints, random points.
  ///
  template <typename R>
  std::vector<R> make_queries( std::vector<R> const & X, std::mt19937 & gen, std::size_t n_random )
  {
    std::vector<R> q;
    R const        inf  = std::numeric_limits<R>::infinity();
    std::size_t    step = std::max<std::size_t>( 1, X.size() / 2000 );  // bound the cost for large n
    for ( std::size_t i = 0; i < X.size(); i += step )
    {
      q.push_back( X[i] );
      q.push_back( std::nextafter( X[i], -inf ) );
      q.push_back( std::nextafter( X[i], inf ) );
      if ( i + 1 < X.size() ) q.push_back( ( X[i] + X[i + 1] ) / 2 );
    }
    q.push_back( X.back() );
    q.push_back( std::nextafter( X.back(), -inf ) );
    q.push_back( std::nextafter( X.back(), inf ) );

    R const range = X.back() - X.front();
    std::uniform_real_distribution<R> in( X.front(), X.back() );
    std::uniform_real_distribution<R> out( -3 * range, 3 * range );
    for ( std::size_t k = 0; k < n_random; ++k ) q.push_back( in( gen ) );
    for ( std::size_t k = 0; k < n_random / 4; ++k ) q.push_back( X.front() + out( gen ) );
    return q;
  }

  ///
  /// @brief Runs every query through find() and checks the result.
  ///
  /// Each result is compared with oracle() and, independently, with the documented
  /// postconditions: a non-degenerate interval that contains the returned point, and
  /// for closed curves a returned point inside the range and congruent to the query.
  ///
  /// @param S       Object under test, already set up on `X`.
  /// @param X       Its nodes.
  /// @param queries Query points.
  /// @param closed  `true` for a periodic curve.
  /// @param label   Prefix of the failure messages.
  ///
  template <typename R, typename I>
  void compare_all(
    Utils::SearchInterval<R, I> & S,
    std::vector<R> const &        X,
    std::vector<R> const &        queries,
    bool                          closed,
    std::string const &           label )
  {
    int bad = 0;
    for ( R x : queries )
    {
      std::pair<I, R> res{ -99, x };
      try
      {
        S.find( res );
      }
      catch ( std::exception const & e )
      {
        check( false, std::format( "{}: x = {} threw: {}", label, double( x ), e.what() ) );
        continue;
      }
      auto const exp = oracle<R, I>( X, x, closed );
      bool       ok  = res.first == exp.first && res.second == exp.second;

      // Documented postconditions, checked without the oracle
      I const n = static_cast<I>( X.size() );
      ok        = ok && res.first >= 0 && res.first <= n - 2 && X[res.first] < X[res.first + 1];
      bool const extrapolated = !closed && ( x < X.front() || x > X.back() );
      if ( ok && !extrapolated )
      {
        R const y = res.second;
        // y lies in the returned interval (or is the right end of the range)
        ok = X[res.first] <= y && ( y < X[res.first + 1] || y == X.back() );
        if ( closed )
        {
          // y is inside the range and differs from x by a whole number of periods
          R const period = X.back() - X.front();
          R const k      = std::round( ( x - y ) / period );
          R const err    = std::abs( x - ( y + k * period ) );
          R const tol    = 8 * std::numeric_limits<R>::epsilon() * ( std::abs( x ) + std::abs( k * period ) + period );
          ok             = ok && X.front() <= y && y <= X.back() && err <= tol;
        }
      }
      if ( !ok && ++bad <= 3 )
        check(
          false,
          std::format(
            "{}: x = {:.17g} -> ({}, {:.17g}), expected ({}, {:.17g})",
            label,
            double( x ),
            res.first,
            double( res.second ),
            exp.first,
            double( exp.second ) ) );
    }
    if ( bad > 3 ) check( false, std::format( "{}: {} mismatches in total", label, bad ) );
  }

  ///
  /// @brief Node sets used by the tests.
  ///
  /// @param kind 0: uniform; 1: clustered near the left end (geometric spacing);
  ///             otherwise random with runs of duplicated nodes.
  /// @param n    Number of nodes.
  /// @param gen  Random generator.
  /// @return     Sorted nodes with at least two distinct values.
  ///
  std::vector<double> make_nodes( int kind, int n, std::mt19937 & gen )
  {
    std::vector<double>                    X( n );
    std::uniform_real_distribution<double> u( 0.0, 1.0 );
    switch ( kind )
    {
      case 0:  // uniform
        for ( int i = 0; i < n; ++i ) X[i] = -5.0 + 10.0 * i / ( n - 1 );
        break;
      case 1:  // clustered near the left end
        for ( int i = 0; i < n; ++i ) X[i] = std::expm1( 12.0 * i / ( n - 1 ) );
        break;
      default:  // random, with runs of duplicated nodes
      {
        double x = 1e3 * u( gen );
        for ( int i = 0; i < n; ++i )
        {
          X[i] = x;
          if ( u( gen ) > 0.3 ) x += u( gen );
        }
        if ( X.back() == X.front() ) X.back() += 1.0;
        break;
      }
    }
    return X;
  }

  // ------------------------------------------------------------------------

  /// Compares find() with the oracle on every node set, size and curve type.
  void test_oracle()
  {
    std::cout << "oracle comparison\n";
    std::mt19937 gen( 12345 );
    for ( int kind = 0; kind < 3; ++kind )
      for ( int n : { 2, 3, 5, 17, 200, 5000, 200000 } )
        for ( bool closed : { false, true } )
        {
          auto        X    = make_nodes( kind, n, gen );
          int         nn   = n;
          double *    p    = X.data();
          bool        cl   = closed;
          bool        ext  = true;
          std::string name = std::format( "kind={} n={} closed={}", kind, n, closed );

          Utils::SearchInterval<double, int> S;
          S.setup( &name, &nn, &p, &cl, &ext );
          compare_all( S, X, make_queries( X, gen, 2000 ), closed, name );
        }
  }

  /// Checks the boundary rules on small hand-made cases with known answers.
  void test_boundaries()
  {
    std::cout << "boundary rules\n";
    std::string name = "bounds";
    bool        ext  = true;

    struct Case
    {
      std::vector<double> X;
      bool                closed;
      double              x;
      int                 pos;
      double              x_out;
    };
    std::vector<Case> cases = {
      // open curve
      { { 0, 1, 2, 3 }, false, 1.0, 1, 1.0 },
      { { 0, 1, 2, 3 }, false, 3.0, 2, 3.0 },    // right end
      { { 0, 1, 2, 3 }, false, -7.0, 0, -7.0 },  // extrapolate left
      { { 0, 1, 2, 3 }, false, 9.0, 2, 9.0 },    // extrapolate right
      // duplicated nodes: never a zero-length interval
      { { 0, 1, 1, 2 }, false, 1.0, 2, 1.0 },
      { { 0, 1, 2, 2, 2 }, false, 2.0, 1, 2.0 },
      { { 0, 1, 2, 2, 2 }, false, 5.0, 1, 5.0 },
      { { 0, 0, 0, 1, 2 }, false, 0.0, 2, 0.0 },
      { { 0, 0, 0, 1, 2 }, false, -1.0, 2, -1.0 },
      // closed curve: wrapping
      { { 0, 1, 2, 3 }, true, 4.5, 1, 1.5 },
      { { 0, 1, 2, 3 }, true, -0.5, 2, 2.5 },
      { { 0, 1, 2, 3 }, true, 3.0, 2, 3.0 },  // right end is not wrapped
      { { 0, 1, 2, 3 }, true, 6.0, 0, 0.0 },
      // wrapped point would round one ulp above X[n-1]: it is kept at X[n-1]
      { { -( 1 + 3 * DBL_EPSILON ), 1.0 }, true, -( 1 + 4 * DBL_EPSILON ), 0, 1.0 },
      // huge magnitudes
      { { 1e300, 1.5e300, 2e300 }, false, 1.7e300, 1, 1.7e300 },
      { { 1e300, 1.5e300, 2e300 }, false, 2e300, 1, 2e300 },
      { { 1e300, 1.5e300, 2e300 }, true, 2.5e300, 1, 1.5e300 },
      { { -2e300, 0.0, 2e300 }, false, 1.0, 1, 1.0 },
    };
    for ( auto & c : cases )
    {
      int      n  = static_cast<int>( c.X.size() );
      double * p  = c.X.data();
      bool     cl = c.closed;

      Utils::SearchInterval<double, int> S;
      S.setup( &name, &n, &p, &cl, &ext );
      std::pair<int, double> r{ -99, c.x };
      S.find( r );
      check(
        r.first == c.pos && r.second == c.x_out,
        std::format( "closed={} x={} -> ({}, {}), expected ({}, {})", c.closed, c.x, r.first, r.second, c.pos, c.x_out ) );
    }
  }

  /// Checks that invalid input throws and leaves the query untouched.
  void test_errors()
  {
    std::cout << "errors\n";
    std::string name   = "errors";
    bool        ext    = true;
    auto        throws = []( auto && f ) {
      try
      {
        f();
      }
      catch ( std::exception const & )
      {
        return true;
      }
      return false;
    };

    std::vector<double> X{ 0, 1, 2, 3 };
    int                 n = 4;
    double *            p = X.data();
    for ( bool closed : { false, true } )
    {
      bool                               cl = closed;
      Utils::SearchInterval<double, int> S;
      S.setup( &name, &n, &p, &cl, &ext );
      // NaN and infinities are built from their bit patterns at run time, as they
      // would arrive from data: with -ffast-math a NaN/Inf constant in the source is
      // undefined behaviour and the compiler may fold it away
      for ( std::uint64_t bits : { 0x7FF8000000000000ull, 0x7FF0000000000000ull, 0xFFF0000000000000ull } )
      {
        volatile std::uint64_t vbits = bits;
        std::uint64_t const    b     = vbits;
        std::pair<int, double> r{ 7, 0.0 };
        std::memcpy( &r.second, &b, sizeof b );
        check( throws( [&] { S.find( r ); } ), std::format( "closed={}: x = {:#x} must throw", closed, b ) );
        check(
          r.first == 7 && std::bit_cast<std::uint64_t>( r.second ) == b,
          std::format( "closed={}: x = {:#x} must leave res unchanged", closed, b ) );
      }
    }

    bool cl = false;
    {
      std::vector<double>                Y{ 1.0 };
      int                                m = 1;
      double *                           q = Y.data();
      Utils::SearchInterval<double, int> S;
      S.setup( &name, &m, &q, &cl, &ext );
      std::pair<int, double> r{ 0, 1.0 };
      check( throws( [&] { S.find( r ); } ), "n = 1 must throw" );
    }
    {
      // Degenerate range throws; after fixing the data the same object works again
      std::vector<double>                Y{ 2.0, 2.0, 2.0 };
      int                                m = 3;
      double *                           q = Y.data();
      Utils::SearchInterval<double, int> S;
      S.setup( &name, &m, &q, &cl, &ext );
      std::pair<int, double> r{ 0, 2.0 };
      check( throws( [&] { S.find( r ); } ), "degenerate range must throw" );
      Y = { 0.0, 1.0, 2.0 };
      q = Y.data();
      S.must_reset();
      r = { 0, 1.5 };
      check( !throws( [&] { S.find( r ); } ) && r.first == 1, "find after recovering from a failed rebuild" );
    }
    {
      // X[n-1] - X[0] overflows
      std::vector<double>                Y{ -1e308, 1e308 };
      int                                m = 2;
      double *                           q = Y.data();
      Utils::SearchInterval<double, int> S;
      S.setup( &name, &m, &q, &cl, &ext );
      std::pair<int, double> r{ 0, 0.0 };
      check( throws( [&] { S.find( r ); } ), "overflowing range must throw" );
    }
    {
      // Closed curve: x - X[0] overflows although x and the range are finite
      std::vector<double>                Y{ -1.7e308, -1.6e308 };
      int                                m  = 2;
      double *                           q  = Y.data();
      bool                               cc = true;
      Utils::SearchInterval<double, int> S;
      S.setup( &name, &m, &q, &cc, &ext );
      std::pair<int, double> r{ 7, 1.7e308 };
      check( throws( [&] { S.find( r ); } ), "overflowing wrap must throw" );
      check( r.first == 7 && r.second == 1.7e308, "overflowing wrap must leave res unchanged" );
    }
    {
      // Relative tolerance on the range: small nodes are fine, a negligible relative
      // range is rejected, and so is a subnormal one (cannot be divided into cells)
      struct T
      {
        std::vector<double> Y;
        bool                must_throw;
        char const *        what;
      };
      for ( auto & t : std::vector<T>{
              { { 0.0, 1e-11 }, false, "{0, 1e-11}" },
              { { 1e-300, 2e-300 }, false, "{1e-300, 2e-300}" },
              { { 1.0, 1.0 + 1e-9 }, false, "{1, 1+1e-9}" },
              { { 1.0, 1.0 + 1e-11 }, true, "{1, 1+1e-11}" },
              { { 1e20, 1e20 + 1e9 }, true, "{1e20, 1e20+1e9}" },
              { { 0.0, 0.0 }, true, "{0, 0}" },
              { { 0.0, 1e-310 }, true, "{0, 1e-310} (subnormal)" } } )
      {
        int                                m = static_cast<int>( t.Y.size() );
        double *                           q = t.Y.data();
        Utils::SearchInterval<double, int> S;
        S.setup( &name, &m, &q, &cl, &ext );
        std::pair<int, double> r{ 0, ( t.Y[0] + t.Y[1] ) / 2 };
        bool const             threw = throws( [&] { S.find( r ); } );
#ifdef __FAST_MATH__
        // -ffast-math flushes subnormals to zero: the subnormal case is not IEEE there
        bool const free_case = std::string_view( t.what ).find( "subnormal" ) != std::string_view::npos;
#else
        bool const free_case = false;
#endif
        check(
          free_case || threw == t.must_throw,
          std::format( "range {} must {}", t.what, t.must_throw ? "throw" : "be accepted" ) );
        if ( !threw ) check( r.first == 0, std::format( "range {}: wrong interval {}", t.what, r.first ) );
      }
    }
    {
      // n shrinks to 1 after a successful rebuild
      std::vector<double>                Y{ 0.0, 1.0 };
      int                                m = 2;
      double *                           q = Y.data();
      Utils::SearchInterval<double, int> S;
      S.setup( &name, &m, &q, &cl, &ext );
      std::pair<int, double> r{ 0, 0.5 };
      S.find( r );
      m = 1;
      check( throws( [&] { S.find( r ); } ), "n = 1 without must_reset must throw" );
    }
    {
      // n shrinks without must_reset(): out of contract, but find() must stay inside
      // X[0..n-1] and return an index in [0, n-2] (ASan reports any overflow)
      std::vector<double> Y( 1000 );
      for ( int i = 0; i < 1000; ++i ) Y[i] = i;
      int                                m = 1000;
      double *                           q = Y.data();
      Utils::SearchInterval<double, int> S;
      S.setup( &name, &m, &q, &cl, &ext );
      std::pair<int, double> r{ 0, 500.5 };
      S.find( r );
      std::vector<double> Z( Y.begin(), Y.begin() + 10 );  // the data really end at n
      q              = Z.data();
      m              = 10;
      bool in_bounds = true;
      for ( double x : { 0.5, 5.5, 9.0, 500.5, 998.9 } )
      {
        r = { 0, x };
        S.find( r );
        in_bounds = in_bounds && r.first >= 0 && r.first <= m - 2;
      }
      check( in_bounds, "n shrunk without must_reset: index must stay in [0, n-2]" );
    }
  }

  /// Checks must_reset() and setup() after the data change.
  void test_reset()
  {
    std::cout << "must_reset / setup\n";
    std::mt19937 gen( 777 );
    std::string  name = "reset";
    bool         cl = false, ext = true;

    auto     X = make_nodes( 0, 1000, gen );
    int      n = static_cast<int>( X.size() );
    double * p = X.data();

    Utils::SearchInterval<double, int> S;
    S.setup( &name, &n, &p, &cl, &ext );
    compare_all( S, X, make_queries( X, gen, 500 ), cl, "initial" );

    // Data changed in place
    for ( auto & x : X ) x = 3.0 * x + 1.0;
    S.must_reset();
    compare_all( S, X, make_queries( X, gen, 500 ), cl, "after in-place change" );

    // Fewer nodes, same buffer
    X.resize( 300 );
    n = 300;
    S.must_reset();
    compare_all( S, X, make_queries( X, gen, 500 ), cl, "after shrinking n" );

    // Pointer moved to a different buffer
    auto Y = make_nodes( 1, 777, gen );
    p      = Y.data();
    n      = static_cast<int>( Y.size() );
    S.must_reset();
    compare_all( S, Y, make_queries( Y, gen, 500 ), cl, "after moving the pointer" );

    // must_reset() takes effect: without it the old table (range [0,3]) is still used
    {
      std::vector<double>                W{ 0, 1, 2, 3 };
      int                                m  = 4;
      double *                           q  = W.data();
      bool                               op = false;
      Utils::SearchInterval<double, int> T;
      T.setup( &name, &m, &q, &op, &ext );
      std::pair<int, double> r{ 0, 2.5 };
      T.find( r );
      for ( auto & w : W ) w *= 10;  // now {0, 10, 20, 30}
      r = { 0, 15.0 };
      T.find( r );
      check( r.first == 2, "without must_reset the stale table is used (15 is beyond the old range)" );
      T.must_reset();
      r = { 0, 15.0 };
      T.find( r );
      check( r.first == 1, "after must_reset 15 lies in [10, 20)" );
    }

    // Table storage grows through every size (128 ... 2048 cells) and back down
    {
      Utils::SearchInterval<double, int> G;
      std::vector<double>                W;
      int                                m = 0;
      double *                           q = nullptr;
      bool                               op = false;
      G.setup( &name, &m, &q, &op, &ext );
      for ( int nn : { 2, 300, 2000, 20000, 200000, 1000000, 50, 100000 } )
      {
        W = make_nodes( 2, nn, gen );
        q = W.data();
        m = nn;
        G.must_reset();
        compare_all( G, W, make_queries( W, gen, 300 ), op, std::format( "growth n={}", nn ) );
      }
    }

    // setup() on new data
    auto     Z  = make_nodes( 2, 4321, gen );
    int      nz = static_cast<int>( Z.size() );
    double * pz = Z.data();
    bool     cz = true;
    S.setup( &name, &nz, &pz, &cz, &ext );
    compare_all( S, Z, make_queries( Z, gen, 500 ), cz, "after setup()" );
  }

  /// Runs find() from several threads, alone and together with must_reset().
  void test_concurrency()
  {
    std::cout << "concurrency\n";
    std::mt19937 gen( 999 );
    std::string  name = "threads";
    bool         cl = true, ext = true;

    auto     X = make_nodes( 2, 20000, gen );
    int      n = static_cast<int>( X.size() );
    double * p = X.data();

    auto                                queries = make_queries( X, gen, 4000 );
    std::vector<std::pair<int, double>> expected;
    for ( double x : queries ) expected.push_back( oracle<double, int>( X, x, cl ) );

    for ( bool with_reset : { false, true } )
    {
      Utils::SearchInterval<double, int> S;
      S.setup( &name, &n, &p, &cl, &ext );

      std::atomic<int>  bad{ 0 };
      std::atomic<bool> stop{ false };
      unsigned const    n_threads = std::max( 4u, std::thread::hardware_concurrency() );

      std::thread resetter;
      if ( with_reset )
        resetter = std::thread( [&] {
          while ( !stop.load() )
          {
            S.must_reset();
            std::this_thread::yield();
          }
        } );

      std::vector<std::thread> pool;
      for ( unsigned t = 0; t < n_threads; ++t )
        pool.emplace_back( [&, t] {
          for ( int rep = 0; rep < 5; ++rep )
            for ( std::size_t k = t; k < queries.size(); k += 3 )
            {
              std::pair<int, double> r{ -99, queries[k] };
              S.find( r );
              if ( r != expected[k] ) ++bad;
            }
        } );
      for ( auto & th : pool ) th.join();
      stop = true;
      if ( resetter.joinable() ) resetter.join();

      check( bad == 0, std::format( "with_reset={}: {} wrong results", with_reset, bad.load() ) );
    }
  }

  /// Repeats the oracle comparison with `float` nodes and `long long` indices.
  void test_other_types()
  {
    std::cout << "float / long long\n";
    std::mt19937 gen( 4242 );
    std::string  name = "float";
    bool         ext  = true;
    for ( int kind : { 1, 2 } )
    for ( bool closed : { false, true } )
    {
      auto Xd = make_nodes( kind, 3000, gen );
      std::vector<float> X( Xd.begin(), Xd.end() );
      long long          n  = static_cast<long long>( X.size() );
      float *            p  = X.data();
      bool               cl = closed;

      Utils::SearchInterval<float, long long> S;
      S.setup( &name, &n, &p, &cl, &ext );
      compare_all( S, X, make_queries( X, gen, 1000 ), closed, std::format( "float kind={} closed={}", kind, closed ) );
    }
  }
}  // namespace

/// Runs every test group. @return 0 if all checks pass, 1 otherwise.
int main()
{
  test_oracle();
  test_boundaries();
  test_errors();
  test_reset();
  test_concurrency();
  test_other_types();

  if ( g_failures == 0 )
  {
    std::cout << "ALL SearchInterval TESTS PASSED\n";
    return 0;
  }
  std::cout << g_failures << " check(s) FAILED\n";
  return 1;
}
