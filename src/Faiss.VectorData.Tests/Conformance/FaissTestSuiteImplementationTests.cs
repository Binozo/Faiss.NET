using VectorData.ConformanceTests;
using VectorData.ConformanceTests.ModelTests;

namespace Faiss.VectorData.Tests.Conformance;

public class FaissTestSuiteImplementationTests : TestSuiteImplementationTests
{
    protected override ICollection<Type> IgnoredTestBases { get; } =
    [
        typeof(HybridSearchTests<>),
        typeof(MultiVectorModelTests<>),
        typeof(NoVectorModelTests<>),
    ];
}
