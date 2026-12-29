using Faiss.VectorData.Tests.Conformance.Support;
using VectorData.ConformanceTests;
using VectorData.ConformanceTests.Support;

namespace Faiss.VectorData.Tests.Conformance;

public class FaissDistanceFunctionTests(FaissDistanceFunctionTests.Fixture fixture)
    : DistanceFunctionTests<int>(fixture), IClassFixture<FaissDistanceFunctionTests.Fixture>
{
    // The suite counts differing floats. faiss counts differing bits and thus needs byte vectors, see BinaryVectorTests.
    public override Task HammingDistance()
        => Assert.ThrowsAsync<NotSupportedException>(base.HammingDistance);

    public new class Fixture : DistanceFunctionTests<int>.Fixture
    {
        public override TestStore TestStore => FaissTestStore.Instance;
    }
}
