# frozen_string_literal: true

require 'etc'
require 'fileutils'
require 'rake/clean'

# Maximum number of parallel compile jobs. GCC/MSVC can need a couple of GB per
# C++20 translation unit, and an over-subscribed build is a classic source of
# compiler crashes. PINS_MAX_CORE (or JOBS) caps it; 16 by default.
def pins_jobs
  cap = ENV['PINS_MAX_CORE'].to_i
  cap = 16 if cap <= 0
  n = ENV['JOBS'].to_i
  n = Etc.nprocessors if n <= 0
  [n, cap].min
end


begin
  require 'colorize'
rescue LoadError
  warn 'Install the colorize gem: gem install colorize'
  exit 1
end

# Avoid removing files named "core" from included libraries such as Eigen.
CLEAN.clear_exclude.exclude { |fn| fn.pathmap('%f').downcase == 'core' }

# Optional shared configuration, searched in parent directories.
config_files = [
  File.expand_path('../Rakefile_configure.rb', __dir__),
  File.expand_path('../../Rakefile_configure.rb', __dir__)
]

if (config = config_files.find { |path| File.exist?(path) })
  require config
else
  COMPILE_DEBUG      = false unless defined?(COMPILE_DEBUG)
  COMPILE_DYNAMIC    = false unless defined?(COMPILE_DYNAMIC)
  COMPILE_EXECUTABLE = true  unless defined?(COMPILE_EXECUTABLE)
end

# MSYS2 non si riconosce dal solo RUBY_PLATFORM: a seconda del pacchetto ruby
# vale "x86_64-pc-msys", "x64-mingw-ucrt" o "x86_64-w64-mingw32", e in qualche
# installazione contiene "linux", nel qual caso il ramo /linux|cygwin/ scattava
# per primo e la build si dichiarava Linux pur usando il toolchain MinGW.
# MSYSTEM e' esportata da MSYS2 in ogni sua shell, quindi la si guarda prima;
# MSYSTEM=MSYS e' la shell POSIX e NON va trattata come MinGW.
OS = if %w(UCRT64 MINGW64 MINGW32 CLANG64 CLANG32 CLANGARM64).include?(ENV['MSYSTEM'].to_s.upcase) then :mingw
     else
       case RUBY_PLATFORM
       when /darwin/       then :mac
       when /msys/         then :mingw
       when /linux|cygwin/ then :linux
       else                     :win
       end
     end

BUILD_TYPE = COMPILE_DEBUG ? 'Debug' : 'Release'

BASE_BUILD_OPTIONS = [
  "-DCMAKE_BUILD_TYPE=#{BUILD_TYPE}",
  "-DUTILS_BUILD_SHARED=#{COMPILE_DYNAMIC ? 'ON' : 'OFF'}",
  "-DUTILS_UPDATE_3RDPARTY=OFF",
  "-DUTILS_ALLOW_NETWORK_FETCH=OFF"
].freeze

def cmake_options(enable_tests:)
  (BASE_BUILD_OPTIONS + [
    "-DUTILS_ENABLE_TESTS=#{enable_tests ? 'ON' : 'OFF'}"
  ]).join(' ')
end

PARALLEL = if OS == :win
             ''
           else
             "--parallel #{pins_jobs}"
           end

def in_dir(path)
  FileUtils.mkdir_p(path)
  Dir.chdir(path) { yield }
end

def visual_studio_arch
  cl = `where cl.exe 2>NUL`.lines.first.to_s.strip

  case cl
  when /(x64|amd64)\\cl\.exe/i then 'x64'
  when /(bin|x86|amd32)\\cl\.exe/i then 'x86'
  else
    raise 'Cannot determine Visual Studio architecture. Run from a Visual Studio Developer Prompt.'
  end
end

def configure_and_build(bits: nil, enable_tests: false, target: 'install')
  in_dir('build') do
    bits_opt = bits ? "-DBITS=#{bits}" : ''
    target_opt = target ? "--target #{target}" : ''
    sh "cmake -G Ninja #{bits_opt} #{cmake_options(enable_tests: enable_tests)} .."
    sh "cmake --build . --config #{BUILD_TYPE} #{target_opt} #{PARALLEL}"
  end
end

def build_and_run_tests
  bits = OS == :win ? visual_studio_arch : nil
  configure_and_build(bits: bits, enable_tests: true, target: nil)
  Dir.chdir('build') { sh "ctest -C #{BUILD_TYPE} --output-on-failure" }
end

desc 'Default task: build'
task default: :build

desc 'Build with CMake/Ninja'
task :build do
  puts "Build (#{OS})".green

  bits = OS == :win ? visual_studio_arch : nil
  configure_and_build(bits: bits, enable_tests: false, target: 'install')
end

desc 'Build tests and run CTest'
task :test do
  build_and_run_tests
end

desc 'Build tests and run CTest'
task :run do
  build_and_run_tests
end

desc 'Clean build artifacts'
task :clean do
  FileUtils.rm_rf(%w[build lib])
end

desc 'Hard reset repository and submodules'
task :git_submodules do
  sh 'git reset --hard'
  sh 'git submodule sync --recursive'
  sh 'git submodule update --init --checkout --recursive'
  sh 'git submodule foreach --recursive git reset --hard'
  sh 'git submodule foreach --recursive git clean -d -x -f'
end

desc 'Hard clean repository'
task :git_clean do
  sh 'git reset --hard'
  sh 'git clean -d -x -f'
end

desc 'Generate compile_commands.json and run cppcheck'
task :cppcheck do
  FileUtils.rm_rf('build')
  in_dir('build') do
    sh 'cmake -DCMAKE_EXPORT_COMPILE_COMMANDS=ON ..'
    sh 'cppcheck --project=compile_commands.json'
  end
end

# ----------------------------------------------------------------------------
# Documentation (doc_generate/: Doxygen -> doxysphinx -> Sphinx, see
# doc_generate/README-DOC.md). The tools come from the conda environment
# `doxygen-doc` (doc_generate/doxygen-doc-env.yml); DOC_CONDA_ENV overrides its
# name. If doxysphinx is already on PATH (environment active) it is used
# directly.
# ----------------------------------------------------------------------------
DOC_DIR       = File.expand_path('doc_generate', __dir__)
DOC_BUILD_DIR = File.join(DOC_DIR, 'build')
DOC_HTML_DIR  = File.join(DOC_BUILD_DIR, 'html')
DOCS_DIR      = File.expand_path('docs', __dir__)

def tool_on_path?(name)
  ENV.fetch('PATH', '').split(File::PATH_SEPARATOR).any? do |dir|
    exe = File.join(dir, name)
    File.file?(exe) && File.executable?(exe)
  end
end

def doc_make_command
  make = ['make', 'html', "BUILD_DIR=#{DOC_BUILD_DIR}"]
  return make if tool_on_path?('doxysphinx')

  conda = ENV['CONDA_EXE']
  conda = 'conda' if conda.nil? || conda.empty?
  env   = ENV.fetch('DOC_CONDA_ENV', 'doxygen-doc')
  [conda, 'run', '--no-capture-output', '-n', env, *make]
end

desc 'Build the documentation (Doxygen + doxysphinx + Sphinx) in doc_generate/build/html'
task :doc do
  abort 'doxygen not found: install it (e.g. brew install doxygen) and retry'.red unless tool_on_path?('doxygen')
  Dir.chdir(DOC_DIR) { sh(*doc_make_command) }
  index = File.join(DOC_HTML_DIR, 'index.html')
  abort "Sphinx produced no #{index}".red unless File.exist?(index)
  log = File.join(DOC_DIR, 'doxygen_warnings.log')
  n   = File.exist?(log) ? File.readlines(log).count { |l| l.include?('warning:') } : 0
  puts "doxygen_warnings.log: #{n} warning(s)".send(n.zero? ? :green : :yellow)
  puts "Documentation: #{index}".green
end

desc 'Build the documentation and copy it into docs/ (published web pages)'
task doc_install: :doc do
  FileUtils.mkdir_p(DOCS_DIR)
  # replace the old site, keeping .nojekyll (needed by GitHub Pages)
  Dir.children(DOCS_DIR).each do |entry|
    next if entry == '.nojekyll'

    FileUtils.rm_rf(File.join(DOCS_DIR, entry))
  end
  FileUtils.cp_r(File.join(DOC_HTML_DIR, '.'), DOCS_DIR)
  FileUtils.touch(File.join(DOCS_DIR, '.nojekyll'))
  puts "Documentation updated in #{DOCS_DIR}".green
end

desc 'Remove the generated documentation in doc_generate/ (docs/ is left alone)'
task :doc_clean do
  %w[build doxygen].each { |d| FileUtils.rm_rf(File.join(DOC_DIR, d)) }
  FileUtils.rm_f(File.join(DOC_DIR, 'doxygen_warnings.log'))
end

desc 'Run CPack from build/'
task :cpack do
  Dir.chdir('build') do
    sh 'cpack -C CPackConfig.cmake'
    sh 'cpack -C CPackSourceConfig.cmake'
  end
end

desc 'get 3rd software'
task :get_3rd do
  FileUtils.rm_rf('build')
  in_dir('build') do
    sh 'cmake -DUTILS_UPDATE_3RDPARTY=ON -DUTILS_ALLOW_NETWORK_FETCH=ON ..'
  end
end

# Compatibility aliases.
task build_osx: :build
task build_linux: :build
task build_mingw: :build
task build_win: :build
task clean_osx: :clean
task clean_linux: :clean
task clean_mingw: :clean
task clean_win: :clean
